//! A small CPU rasteriser for a model's picture: thumbnails, a still where
//! there is no GPU, and the reference the GPU view is compared against.
//!
//! It draws what a material says: base colour and its texture, vertex colours,
//! normal maps, emissive light, alpha cut out or blended, unlit surfaces,
//! skins and morph targets. Light comes from near the eye, both sides alike, with a
//! little ambient. Edges are smoothed by drawing at twice the size and
//! averaging.

use super::picture::srgb_to_linear;
use super::texture::{AlphaMode, ModelTexture};
use super::{Model, ModelMaterial};
use crate::camera::OrbitCamera;
use glam::{Mat4, Vec2, Vec3, Vec4};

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
    render_posed(model, camera, options, None)
}

/// Draw `model` seen by `camera`, at rest or `pose` seconds into an animation.
#[must_use]
pub fn render_posed(
    model: &Model,
    camera: &OrbitCamera,
    options: &RasterOptions,
    pose: Option<(usize, f32)>,
) -> Vec<u8> {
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
    let shade = Shade {
        light,
        ambient: options.ambient,
    };

    let mut target = Target::new(w, h, options.background);
    let mut blended = Vec::new();
    let transforms = model.part_transforms(pose);
    for (index, (part, model_matrix)) in model.parts().iter().zip(transforms).enumerate() {
        let material = model.material_of(part);
        let posed = model.posed_mesh(index, pose);
        let (mesh, matrix) = match &posed {
            Some(mesh) => (mesh, Mat4::IDENTITY),
            None => (part.mesh(), model_matrix),
        };
        let mvp = view_projection * matrix;
        let normal_matrix = matrix.inverse().transpose();
        let texture = |t: Option<ModelTexture>| {
            let t = t?;
            let image = model.images().get(t.image())?;
            let uvs = part.texcoords(t.texcoord())?;
            Some((t, image, uvs))
        };
        let base = texture(material.base_color_texture());
        let emissive = texture(material.emissive_texture());
        let bump = texture(material.normal_texture().map(|(t, _)| t));
        let colors = part.colors();
        for (t, tri) in mesh.vertices().chunks_exact(3).enumerate() {
            let clip: [Vec4; 3] = std::array::from_fn(|i| mvp * Vec3::from(tri[i].pos).extend(1.0));
            if clip.iter().any(|c| c.w <= 1e-6) {
                continue;
            }
            let corner = |i: usize| {
                let v = t * 3 + i;
                Corner {
                    normal: normal_matrix
                        .transform_vector3(Vec3::from(tri[i].normal))
                        .normalize_or_zero(),
                    base_uv: base.map_or(Vec2::ZERO, |(tex, _, uvs)| Vec2::from(tex.map(uvs[v]))),
                    emissive_uv: emissive
                        .map_or(Vec2::ZERO, |(tex, _, uvs)| Vec2::from(tex.map(uvs[v]))),
                    normal_uv: bump.map_or(Vec2::ZERO, |(tex, _, uvs)| Vec2::from(tex.map(uvs[v]))),
                    color: colors.map_or(Vec4::ONE, |c| Vec4::from(c[v])),
                }
            };
            let corners = [corner(0), corner(1), corner(2)];
            let world: [Vec3; 3] =
                std::array::from_fn(|i| matrix.transform_point3(Vec3::from(tri[i].pos)));
            let face = (world[1] - world[0])
                .cross(world[2] - world[0])
                .normalize_or_zero();
            let surface = Surface {
                material: &material,
                base,
                emissive,
                bump: bump.map(|b| (b, tangents(&world, &corners))),
                face,
            };
            let fragment = |b: Vec3| shade.fragment(&surface, &corners, b);
            if material.alpha_mode() == AlphaMode::Blend {
                let depth = clip.iter().map(|c| c.z / c.w).sum::<f32>();
                blended.push((
                    depth,
                    clip,
                    corners,
                    index,
                    face,
                    surface.bump.map(|(_, t)| t),
                ));
            } else {
                target.triangle(clip, &fragment, false);
            }
        }
    }
    // Blended surfaces go over everything opaque, farthest first.
    blended.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, clip, corners, index, face, frame) in blended {
        let part = &model.parts()[index];
        let material = model.material_of(part);
        let texture = |t: Option<ModelTexture>| {
            let t = t?;
            let image = model.images().get(t.image())?;
            let uvs = part.texcoords(t.texcoord())?;
            Some((t, image, uvs))
        };
        let surface = Surface {
            material: &material,
            base: texture(material.base_color_texture()),
            emissive: texture(material.emissive_texture()),
            bump: texture(material.normal_texture().map(|(t, _)| t)).zip(frame),
            face,
        };
        target.triangle(clip, &|b| shade.fragment(&surface, &corners, b), true);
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

/// A triangle's tangent and bitangent: where U and V increase across it.
fn tangents(world: &[Vec3; 3], c: &[Corner; 3]) -> (Vec3, Vec3) {
    let (e1, e2) = (world[1] - world[0], world[2] - world[0]);
    let (d1, d2) = (
        c[1].normal_uv - c[0].normal_uv,
        c[2].normal_uv - c[0].normal_uv,
    );
    let det = d1.x * d2.y - d2.x * d1.y;
    if det.abs() < 1e-12 {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let t = (e1 * d2.y - e2 * d1.y) / det;
    let b = (e2 * d1.x - e1 * d2.x) / det;
    (t.normalize_or_zero(), b.normalize_or_zero())
}

type Bump<'a> = (ModelTexture, &'a super::ModelImage, &'a [[f32; 2]]);

type Bound<'a> = Option<Bump<'a>>;

/// A triangle corner's values, interpolated across it.
#[derive(Clone, Copy)]
struct Corner {
    normal: Vec3,
    base_uv: Vec2,
    emissive_uv: Vec2,
    normal_uv: Vec2,
    color: Vec4,
}

struct Surface<'a> {
    material: &'a ModelMaterial,
    base: Bound<'a>,
    emissive: Bound<'a>,
    /// The normal map and the triangle's tangent and bitangent.
    bump: Option<(Bump<'a>, (Vec3, Vec3))>,
    face: Vec3,
}

struct Shade {
    light: Vec3,
    ambient: f32,
}

impl Shade {
    /// The linear, straight-alpha colour at barycentric `b`, or `None` where
    /// an alpha mask cuts the surface away.
    fn fragment(&self, s: &Surface, c: &[Corner; 3], b: Vec3) -> Option<Vec4> {
        let mix4 = |f: fn(&Corner) -> Vec4| f(&c[0]) * b.x + f(&c[1]) * b.y + f(&c[2]) * b.z;
        let mix2 = |f: fn(&Corner) -> Vec2| f(&c[0]) * b.x + f(&c[1]) * b.y + f(&c[2]) * b.z;
        let mut color = Vec4::from(s.material.base_color_factor()) * mix4(|c| c.color);
        if let Some((tex, image, _)) = s.base {
            let t = image.sample(mix2(|c| c.base_uv).to_array(), tex.wrap());
            color *= Vec4::new(
                srgb_to_linear(t[0]),
                srgb_to_linear(t[1]),
                srgb_to_linear(t[2]),
                t[3],
            );
        }
        match s.material.alpha_mode() {
            AlphaMode::Mask(cutoff) if color.w < cutoff => return None,
            AlphaMode::Opaque | AlphaMode::Mask(_) => color.w = 1.0,
            AlphaMode::Blend => {}
        }
        let mut rgb = color.truncate();
        if !s.material.unlit() {
            let mut n =
                (c[0].normal * b.x + c[1].normal * b.y + c[2].normal * b.z).normalize_or(s.face);
            if let Some(((tex, image, _), (t, bt))) = s.bump {
                let scale = s.material.normal_texture().map_or(1.0, |(_, k)| k);
                let m = image.sample(mix2(|c| c.normal_uv).to_array(), tex.wrap());
                let (x, y, z) = (
                    (m[0] * 2.0 - 1.0) * scale,
                    (m[1] * 2.0 - 1.0) * scale,
                    m[2] * 2.0 - 1.0,
                );
                // Re-square the frame around the smooth normal before bending it.
                let t = (t - n * n.dot(t)).normalize_or_zero();
                let bt = (bt - n * n.dot(bt) - t * t.dot(bt)).normalize_or_zero();
                n = (t * x + bt * y + n * z).normalize_or(n);
            }
            rgb *= self.ambient + (1.0 - self.ambient) * n.dot(self.light).abs();
        }
        let mut glow = Vec3::from(s.material.emissive());
        if let Some((tex, image, _)) = s.emissive {
            let t = image.sample(mix2(|c| c.emissive_uv).to_array(), tex.wrap());
            glow *= Vec3::new(
                srgb_to_linear(t[0]),
                srgb_to_linear(t[1]),
                srgb_to_linear(t[2]),
            );
        }
        Some((rgb + glow).extend(color.w))
    }
}

fn to_srgb(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let v = (s * 255.0 + 0.5) as u8;
    v
}

struct Target {
    width: u32,
    height: u32,
    /// Linear, premultiplied colour and coverage.
    color: Vec<Vec4>,
    depth: Vec<f32>,
}

impl Target {
    fn new(width: u32, height: u32, background: [u8; 4]) -> Self {
        let n = (width * height) as usize;
        let a = f32::from(background[3]) / 255.0;
        let rgb = Vec3::new(
            srgb_to_linear(f32::from(background[0]) / 255.0),
            srgb_to_linear(f32::from(background[1]) / 255.0),
            srgb_to_linear(f32::from(background[2]) / 255.0),
        );
        Self {
            width,
            height,
            color: vec![(rgb * a).extend(a); n],
            depth: vec![f32::INFINITY; n],
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn triangle(&mut self, clip: [Vec4; 3], fragment: &dyn Fn(Vec3) -> Option<Vec4>, blend: bool) {
        let (w, h) = (self.width as f32, self.height as f32);
        let screen = clip.map(|c| {
            let ndc = c.truncate() / c.w;
            Vec3::new((ndc.x + 1.0) * 0.5 * w, (1.0 - ndc.y) * 0.5 * h, ndc.z)
        });
        let inv_w = clip.map(|c| 1.0 / c.w);
        let [p0, p1, p2] = screen;
        let area = edge(p0, p1, p2);
        if area.abs() < 1e-12 || !area.is_finite() {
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
                let i = (y * self.width + x) as usize;
                if !(0.0..=1.0).contains(&z) || z >= self.depth[i] {
                    continue;
                }
                // Attributes interpolate in 3D, not on the screen.
                let q = Vec3::new(b0 * inv_w[0], b1 * inv_w[1], b2 * inv_w[2]);
                let Some(rgba) = fragment(q / (q.x + q.y + q.z)) else {
                    continue;
                };
                if blend {
                    let a = rgba.w.clamp(0.0, 1.0);
                    self.color[i] = (rgba.truncate() * a).extend(a) + self.color[i] * (1.0 - a);
                } else {
                    self.depth[i] = z;
                    self.color[i] = rgba.truncate().extend(1.0);
                }
            }
        }
    }

    /// Average each 2×2 block into one straight sRGB pixel.
    fn downsample(&self) -> Vec<u8> {
        let (w, h) = (self.width / 2, self.height / 2);
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let mut sum = Vec4::ZERO;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    sum += self.color[((y * 2 + dy) * self.width + x * 2 + dx) as usize];
                }
                let px = sum / 4.0;
                let rgb = if px.w > 0.0 {
                    px.truncate() / px.w
                } else {
                    Vec3::ZERO
                };
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let a = (px.w.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                out.extend([to_srgb(rgb.x), to_srgb(rgb.y), to_srgb(rgb.z), a]);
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
