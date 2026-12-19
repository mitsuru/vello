// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::Level;
use crate::dispatch::multi_threaded::{
    RecordedCommand, RecordedCommandSender, RecordedCommandTask, RenderTask, RenderTaskType,
};
use vello_common::clip::{ClipRef, PathDataRef};
use vello_common::geometry::RectU16;
use vello_common::strip_generator::{StripGenerator, StripStorage};
use vello_common::util::strip_bbox;
use vello_common::viewport::layer_needs_clip;

#[derive(Debug)]
pub(crate) struct Worker {
    strip_generator: StripGenerator,
    strip_storage: StripStorage,
    thread_id: u8,
}

impl Worker {
    pub(crate) fn new(width: u16, height: u16, thread_id: u8, level: Level) -> Self {
        let strip_generator = StripGenerator::new(width, height, level);
        let strip_storage = StripStorage::default();

        Self {
            strip_generator,
            strip_storage,
            thread_id,
        }
    }

    pub(crate) fn init(&mut self, storage: StripStorage) {
        self.strip_storage = storage;
    }

    pub(crate) fn thread_id(&self) -> u8 {
        self.thread_id
    }

    pub(crate) fn reset(&mut self, width: u16, height: u16) {
        self.strip_generator.reset(width, height);
    }

    pub(crate) fn run_render_task(
        &mut self,
        mut render_task: RenderTask,
        result_sender: &mut RecordedCommandSender,
    ) {
        let task_idx = render_task.idx;
        let mut runs = render_task.allocation_group.viewports.iter();
        let mut end = 0;
        let mut path_clip = None;
        for (index, task) in render_task
            .allocation_group
            .render_tasks
            .drain(..)
            .enumerate()
        {
            if index == end {
                let run = runs.next().expect("each command must have a viewport");
                end = run.end;
                if self.strip_generator.width() != run.size.width()
                    || self.strip_generator.height() != run.size.height()
                {
                    self.strip_generator
                        .reset(run.size.width(), run.size.height());
                }
                path_clip = run.clip_path.as_ref().map(|c| ClipRef {
                    path: PathDataRef {
                        strips: c.strips.as_ref(),
                        alphas: c.alphas.as_ref(),
                        bbox: c.bbox,
                    },
                    shape: c.shape,
                });
            }
            match task {
                RenderTaskType::FillRect {
                    needs_bbox,
                    rect,
                    paint,
                    blend_mode,
                    mask,
                } => {
                    let start = self.strip_storage.strips.len();

                    self.strip_generator.generate_filled_rect_fast(
                        &rect,
                        &mut self.strip_storage,
                        path_clip,
                    );
                    let end = self.strip_storage.strips.len();

                    render_task.allocation_group.recorded_commands.push(
                        RecordedCommand::RenderPath {
                            thread_id: self.thread_id,
                            strips: start..end,
                            bbox: if needs_bbox {
                                strip_bbox(&self.strip_storage.strips[start..end])
                            } else {
                                None
                            },
                            blend_mode,
                            paint,
                            mask,
                        },
                    );
                }
                RenderTaskType::FillPath {
                    needs_bbox,
                    path_range,
                    transform,
                    paint,
                    fill_rule,
                    blend_mode,
                    aliasing_threshold,
                    mask,
                } => {
                    let start = self.strip_storage.strips.len();
                    let path = &render_task.allocation_group.path
                        [path_range.start as usize..path_range.end as usize];

                    self.strip_generator.generate_filled_path(
                        path.iter().copied(),
                        fill_rule,
                        transform,
                        aliasing_threshold,
                        &mut self.strip_storage,
                        path_clip.map(|clip| clip.path),
                    );
                    let end = self.strip_storage.strips.len();

                    let recorded_command = RecordedCommand::RenderPath {
                        thread_id: self.thread_id,
                        strips: start..end,
                        bbox: if needs_bbox {
                            strip_bbox(&self.strip_storage.strips[start..end])
                        } else {
                            None
                        },
                        blend_mode,
                        paint,
                        mask,
                    };

                    render_task
                        .allocation_group
                        .recorded_commands
                        .push(recorded_command);
                }
                RenderTaskType::StrokePath {
                    needs_bbox,
                    path_range,
                    transform,
                    paint,
                    blend_mode,
                    stroke,
                    aliasing_threshold,
                    mask,
                } => {
                    let start = self.strip_storage.strips.len();
                    let path = &render_task.allocation_group.path
                        [path_range.start as usize..path_range.end as usize];

                    self.strip_generator.generate_stroked_path(
                        path.iter().copied(),
                        &stroke,
                        transform,
                        aliasing_threshold,
                        &mut self.strip_storage,
                        path_clip.map(|clip| clip.path),
                    );
                    let end = self.strip_storage.strips.len();

                    let recorded_command = RecordedCommand::RenderPath {
                        thread_id: self.thread_id,
                        strips: start..end,
                        bbox: if needs_bbox {
                            strip_bbox(&self.strip_storage.strips[start..end])
                        } else {
                            None
                        },
                        blend_mode,
                        paint,
                        mask,
                    };

                    render_task
                        .allocation_group
                        .recorded_commands
                        .push(recorded_command);
                }
                RenderTaskType::PushLayer {
                    filter_data,
                    clip_path,
                    blend_mode,
                    opacity,
                    mask,
                    fill_rule,
                    aliasing_threshold,
                } => {
                    let needs_clip =
                        clip_path.is_some() || layer_needs_clip(blend_mode, filter_data.is_some());
                    let clip_path = clip_path.map(|(path_range, transform)| {
                        let path = &render_task.allocation_group.path
                            [path_range.start as usize..path_range.end as usize];
                        (
                            path.iter().copied(),
                            fill_rule,
                            transform,
                            aliasing_threshold,
                        )
                    });
                    let range = needs_clip
                        .then(|| {
                            self.strip_generator.generate_layer_clip(
                                clip_path,
                                path_clip,
                                &mut self.strip_storage,
                            )
                        })
                        .flatten();
                    let (clip, clip_bbox) = match range {
                        Some(range) => {
                            let bbox = strip_bbox(&self.strip_storage.strips[range.clone()])
                                .unwrap_or(RectU16::ZERO);
                            (Some(range), Some(bbox))
                        }
                        None => (None, None),
                    };

                    let recorded_command = RecordedCommand::PushLayer {
                        filter_data,
                        thread_id: self.thread_id,
                        clip_path: clip,
                        clip_bbox,
                        blend_mode,
                        mask,
                        opacity,
                    };

                    render_task
                        .allocation_group
                        .recorded_commands
                        .push(recorded_command);
                }
                RenderTaskType::PopLayer => {
                    render_task
                        .allocation_group
                        .recorded_commands
                        .push(RecordedCommand::PopLayer);
                }
            }
        }

        let task = RecordedCommandTask {
            allocation_group: render_task.allocation_group,
        };

        result_sender.send(task_idx as usize, task).unwrap();
    }

    pub(crate) fn finalize(&mut self) -> StripStorage {
        std::mem::take(&mut self.strip_storage)
    }
}
