//! A small CPU rasteriser for a model's picture: thumbnails, and a still where
//! there is no GPU.
//!
//! Every triangle is drawn with a depth buffer and lit from the eye with a
//! little ambient, both sides alike. Edges are smoothed by drawing at twice the
//! size and averaging.

use super::Model;
use crate::camera::OrbitCamera;
use glam::{Vec3, Vec4};

/// What the picture looks like.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterOptions {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The colour behind the model, straight RGBA.
    pub background: [u8; 4],
    /// How bright the side away from the light is, 0 to 1.
    pub ambient: f32,
    /// Where the light comes from, relative to the eye: x right, y up, z back.
    pub light: Vec3,
}

impl Default for RasterOptions {
    fn default() -> Self {
        Self {
            width: 256,
            height: 256,
            background: [0, 0, 0, 0],
            ambient: 0.25,
            light: Vec3::new(-0.4, 0.6, 1.0),
        }
    }
}

/// Draw `model` at rest seen by `camera`, as straight RGBA rows.
#[must_use]
pub fn render(model: &Model, camera: &OrbitCamera, options: &RasterOptions) -> Vec<u8> {
    let (w, h) = (options.width.max(1) * 2, options.height.max(1) * 2);
    #[allow(clippy::cast_precision_loss)]
    let aspect = w as f32 / h as f32;
    let view_projection = camera.view_projection(aspect);
    let eye = camera.eye();
    let forward = (camera.target() - eye).normalize_or_zero();
    let right = forward.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(forward);
    let l = options.light.normalize_or_zero();
    let light = (right * l.x + up * l.y - forward * l.z).normalize_or_zero();

    let mut target = Target::new(w, h, options.background);
    let transforms = model.part_transforms(None);
    for (part, model_matrix) in model.parts().iter().zip(transforms) {
        let color = model.material_of(part).base_color();
        let mvp = view_projection * model_matrix;
        let normal_matrix = model_matrix.inverse().transpose();
        for tri in part.mesh().vertices().chunks_exact(3) {
            let clip: [Vec4; 3] = std::array::from_fn(|i| mvp * Vec3::from(tri[i].pos).extend(1.0));
            if clip.iter().any(|c| c.w <= 1e-6) {
                continue;
            }
            let a = Vec3::from(tri[0].pos);
            let face = (Vec3::from(tri[1].pos) - a).cross(Vec3::from(tri[2].pos) - a);
            let n = normal_matrix.transform_vector3(face).normalize_or_zero();
            let lit = options.ambient + (1.0 - options.ambient) * n.dot(light).abs();
            let rgb = [color[0], color[1], color[2]].map(|c| to_srgb(c * lit));
            target.triangle(clip, rgb);
        }
    }
    target.downsample()
}

/// Draw `model` framed from the usual three-quarter angle.
#[must_use]
pub fn thumbnail(model: &Model, options: &RasterOptions) -> Vec<u8> {
    let bounds = model.bounds();
    let camera = OrbitCamera::new().framing(bounds.center(), bounds.radius());
    render(model, &camera, options)
}

fn to_srgb(linear: f32) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let v = (linear.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8;
    v
}

struct Target {
    width: u32,
    height: u32,
    color: Vec<[u8; 4]>,
    depth: Vec<f32>,
}

impl Target {
    fn new(width: u32, height: u32, background: [u8; 4]) -> Self {
        let n = (width * height) as usize;
        Self {
            width,
            height,
            color: vec![background; n],
            depth: vec![f32::INFINITY; n],
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn triangle(&mut self, clip: [Vec4; 3], rgb: [u8; 3]) {
        let (w, h) = (self.width as f32, self.height as f32);
        let screen = clip.map(|c| {
            let ndc = c.truncate() / c.w;
            Vec3::new((ndc.x + 1.0) * 0.5 * w, (1.0 - ndc.y) * 0.5 * h, ndc.z)
        });
        let [p0, p1, p2] = screen;
        let area = edge(p0, p1, p2);
        if area.abs() < 1e-12 {
            return;
        }
        let min_x = p0.x.min(p1.x).min(p2.x).floor().max(0.0) as u32;
        let max_x = p0.x.max(p1.x).max(p2.x).ceil().min(w - 1.0).max(0.0) as u32;
        let min_y = p0.y.min(p1.y).min(p2.y).floor().max(0.0) as u32;
        let max_y = p0.y.max(p1.y).max(p2.y).ceil().min(h - 1.0).max(0.0) as u32;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let p = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, 0.0);
                let b0 = edge(p1, p2, p) / area;
                let b1 = edge(p2, p0, p) / area;
                let b2 = edge(p0, p1, p) / area;
                if b0 < 0.0 || b1 < 0.0 || b2 < 0.0 {
                    continue;
                }
                let z = b0 * p0.z + b1 * p1.z + b2 * p2.z;
                if !(0.0..=1.0).contains(&z) {
                    continue;
                }
                let i = (y * self.width + x) as usize;
                if z < self.depth[i] {
                    self.depth[i] = z;
                    self.color[i] = [rgb[0], rgb[1], rgb[2], 255];
                }
            }
        }
    }

    /// Average each 2×2 block into one pixel.
    fn downsample(&self) -> Vec<u8> {
        let (w, h) = (self.width / 2, self.height / 2);
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let mut sum = [0_u32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let px = self.color[((y * 2 + dy) * self.width + x * 2 + dx) as usize];
                    for c in 0..4 {
                        sum[c] += u32::from(px[c]);
                    }
                }
                #[allow(clippy::cast_possible_truncation)]
                out.extend(sum.map(|s| ((s + 2) / 4) as u8));
            }
        }
        out
    }
}

fn edge(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[cfg(test)]
#[path = "raster_tests.rs"]
mod tests;
