//! Picking a mesh's level of detail from the camera, and the per-draw level
//! and morph weight the vertex shader reads.

use glam::{Mat4, Vec3};
use iced::wgpu;
use std::ops::Range;

/// The most levels a chunk can have; the parameter table holds every one.
pub(crate) const MAX_LEVELS: usize = 16;

/// Steps between two levels' morph weights.
const MORPH_STEPS: usize = 64;

const ENTRY: u64 = 16;

/// The level a chunk is drawn at, as a [`DrawCall`](crate::DrawCall) carries it.
#[derive(Debug, Clone, Copy)]
pub struct LodDraw<'a> {
    /// The chunk's morph targets, one `[x, y, z, last level]` per vertex.
    pub targets: &'a wgpu::Buffer,
    /// The level drawn, 0 being the full mesh.
    pub level: u32,
    /// How far (0 to 1) the level's vertices have slid toward the next
    /// coarser level.
    pub weight: f32,
}

/// What [`RenderPipeline3D::draw_lod`](crate::RenderPipeline3D::draw_lod)
/// needs from the camera to pick each chunk's level: the coarsest whose
/// simplification error covers at most `max_error` pixels on screen.
#[derive(Debug, Clone, Copy)]
pub struct LodView {
    view_projection: Mat4,
    eye: Vec3,
    /// Pixels one unit covers at distance 1 (perspective) or anywhere
    /// (orthographic).
    pixel_scale: f32,
    perspective: bool,
    max_error: f32,
    cull: bool,
}

impl LodView {
    /// The view of a camera at `eye` drawing `view_projection` into a
    /// viewport `viewport_height` pixels tall. Levels keep their error under
    /// a pixel, and chunks out of view are skipped.
    #[must_use]
    pub fn new(view_projection: Mat4, eye: Vec3, viewport_height: f32) -> Self {
        // The projection's vertical scale times the view's unit rows: the
        // length of the clip-space y row is the scale itself.
        let y_scale = view_projection.row(1).truncate().length();
        let perspective = view_projection.row(3).truncate().length() > 1e-6;
        Self {
            view_projection,
            eye,
            pixel_scale: y_scale * viewport_height * 0.5,
            perspective,
            max_error: 1.0,
            cull: true,
        }
    }

    /// The most error, in pixels, a level may show (default 1).
    #[must_use]
    pub fn max_error(mut self, pixels: f32) -> Self {
        self.max_error = pixels.max(f32::EPSILON);
        self
    }

    /// Whether to skip chunks out of view (default `true`). A shadow pass
    /// keeps them, since what is off screen can cast onto what is on it.
    #[must_use]
    pub fn cull(mut self, cull: bool) -> Self {
        self.cull = cull;
        self
    }

    pub(crate) fn culls(&self) -> bool {
        self.cull
    }

    pub(crate) fn error_budget(&self) -> f32 {
        self.max_error
    }

    /// Pixels one unit of a sphere at `center` with `radius` covers at most.
    pub(crate) fn pixels_per_unit(&self, center: Vec3, radius: f32) -> f32 {
        if !self.perspective {
            return self.pixel_scale;
        }
        let distance = (center - self.eye).length() - radius;
        // Inside the sphere, or nearly: draw it at full detail.
        self.pixel_scale / distance.max(radius * 1e-3).max(1e-6)
    }
}

/// Pixels one unit of a chunk with box `min`..`max` covers at most, over
/// the instances at `models` that see it; `None` when `cull` and none does.
pub(crate) fn chunk_pixels(
    view: &LodView,
    min: Vec3,
    max: Vec3,
    models: &[Mat4],
    cull: bool,
) -> Option<f32> {
    let center = (min + max) * 0.5;
    let radius = (max - min).length() * 0.5;
    let mut best: Option<f32> = None;
    for m in models {
        if cull && crate::math::frustum::box_outside_view(view.view_projection * *m, min, max) {
            continue;
        }
        let scale = m
            .x_axis
            .truncate()
            .length()
            .max(m.y_axis.truncate().length())
            .max(m.z_axis.truncate().length());
        let pixels = scale * view.pixels_per_unit(m.transform_point3(center), radius * scale);
        best = Some(best.map_or(pixels, |b| b.max(pixels)));
    }
    best
}

/// The table of every level and morph weight a draw can bind: entry 0 morphs
/// nothing, then `MORPH_STEPS + 1` weights for each level.
pub(crate) fn params_table(device: &wgpu::Device) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    let mut entries = vec![[-1.0_f32, 0.0, 0.0, 0.0]];
    for level in 0..MAX_LEVELS {
        for step in 0..=MORPH_STEPS {
            #[allow(clippy::cast_precision_loss)]
            entries.push([level as f32, step as f32 / MORPH_STEPS as f32, 0.0, 0.0]);
        }
    }
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ic3d LOD parameters"),
        contents: bytemuck::cast_slice(&entries),
        usage: wgpu::BufferUsages::VERTEX,
    })
}

/// The bytes of the table entry for `lod`, `(level, weight)`, or for no
/// morph when `None`.
pub(crate) fn params_range(lod: Option<(u32, f32)>) -> Range<u64> {
    let entry = lod.map_or(0, |(level, weight)| {
        let level = (level as usize).min(MAX_LEVELS - 1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let step = (weight.clamp(0.0, 1.0) * MORPH_STEPS as f32).round() as usize;
        1 + level * (MORPH_STEPS + 1) + step
    }) as u64;
    entry * ENTRY..(entry + 1) * ENTRY
}

#[cfg(test)]
#[path = "lod_tests.rs"]
mod tests;
