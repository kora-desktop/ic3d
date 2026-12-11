//! A small CPU rasteriser for a model's picture: thumbnails, a still where
//! there is no GPU, and the reference the GPU view is compared against.
//!
//! It draws what a material says: base colour, metallic and roughness with
//! their textures, vertex colours, normal and occlusion maps, emissive light,
//! alpha cut out or blended, unlit surfaces, the PBR extension layers
//! ([`super::shading`]), skins and morph targets, lines and points. Light
//! comes from a neutral studio environment, a light near the eye and the
//! file's own lights; both sides of a surface are lit alike. Edges are
//! smoothed by drawing at twice the size and averaging.

use super::picture::{srgb_to_linear, ModelImage};
use super::shading;
use super::texture::AlphaMode;
use super::{LightKind, Model, ModelMaterial, PlacedLight, TextureSlot};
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
    let aspect = aspect(options);
    let eye = camera.eye();
    let forward = (camera.target() - eye).normalize_or_zero();
    let right = forward.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(forward);
    let view = View {
        view_projection: camera.view_projection(aspect),
        eye,
        right,
        up,
        forward,
    };
    draw(model, &view, options, pose)
}

/// Draw `model` through camera `index` of [`Model::cameras`], at rest or
/// `pose` seconds into an animation; `None` when there is no such camera.
#[must_use]
pub fn render_camera(
    model: &Model,
    index: usize,
    options: &RasterOptions,
    pose: Option<(usize, f32)>,
) -> Option<Vec<u8>> {
    let camera = model.cameras().get(index)?;
    let view = model.camera_view(index, pose)?;
    let world = view.inverse();
    let view = View {
        view_projection: camera.projection_matrix(aspect(options)) * view,
        eye: world.w_axis.truncate(),
        right: world.x_axis.truncate(),
        up: world.y_axis.truncate(),
        forward: -world.z_axis.truncate(),
    };
    Some(draw(model, &view, options, pose))
}

#[allow(clippy::cast_precision_loss)]
fn aspect(options: &RasterOptions) -> f32 {
    options.width.max(1) as f32 / options.height.max(1) as f32
}

/// Where the picture is seen from: the clip transform, the eye and its axes.
struct View {
    view_projection: Mat4,
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
}

/// The head light's brightness: a white surface square to it shows about
/// 0.6 from it alone.
pub(crate) const HEAD_LIGHT: f32 = 1.9;

fn draw(
    model: &Model,
    view: &View,
    options: &RasterOptions,
    pose: Option<(usize, f32)>,
) -> Vec<u8> {
    let (w, h) = (options.width.max(1) * 2, options.height.max(1) * 2);
    let l = options.light.normalize_or_zero();
    let light = (view.right * l.x + view.up * l.y - view.forward * l.z).normalize_or_zero();
    let shade = Shade {
        light,
        ambient: options.ambient * 4.0,
        lights: model.placed_lights(pose),
        eye: view.eye,
    };

    let mut target = Target::new(w, h, options.background);
    let mut blended = Vec::new();
    let transforms = model.part_transforms(pose);
    let materials = model.materials_at(pose);
    let material_of = |part: &super::ModelPart| {
        part.material()
            .and_then(|i| materials.get(i))
            .cloned()
            .unwrap_or_default()
    };
    let visible = model.part_visibility(pose);
    for (index, (part, model_matrix)) in model.parts().iter().zip(transforms).enumerate() {
        if !visible[index] {
            continue;
        }
        let material = material_of(part);
        let posed = model.posed_mesh(index, pose);
        let (mesh, matrix) = match &posed {
            Some(mesh) => (mesh, Mat4::IDENTITY),
            None => (part.mesh(), model_matrix),
        };
        let mvp = view.view_projection * matrix;
        let normal_matrix = matrix.inverse().transpose();
        let sets = [part.texcoords(0), part.texcoords(1)];
        let frame_set = material
            .normal_texture()
            .map_or(0, |(t, _)| t.texcoord())
            .min(1);
        let colors = part.colors();
        let see_through =
            material.alpha_mode() == AlphaMode::Blend || material.layers().transmission > 0.0;
        for (t, tri) in mesh.vertices().chunks_exact(3).enumerate() {
            let clip: [Vec4; 3] = std::array::from_fn(|i| mvp * Vec3::from(tri[i].pos).extend(1.0));
            if clip.iter().any(|c| c.w <= 1e-6) {
                continue;
            }
            let corner = |i: usize| {
                let v = t * 3 + i;
                let uv = |s: Option<&[[f32; 2]]>| {
                    s.and_then(|s| s.get(v))
                        .map_or(Vec2::ZERO, |&uv| Vec2::from(uv))
                };
                Corner {
                    normal: normal_matrix
                        .transform_vector3(Vec3::from(tri[i].normal))
                        .normalize_or_zero(),
                    uv: [uv(sets[0]), uv(sets[1])],
                    color: colors.map_or(Vec4::ONE, |c| Vec4::from(c[v])),
                    world: matrix.transform_point3(Vec3::from(tri[i].pos)),
                }
            };
            let corners = [corner(0), corner(1), corner(2)];
            let world = corners.map(|c| c.world);
            let face = (world[1] - world[0])
                .cross(world[2] - world[0])
                .normalize_or_zero();
            let frame = sets[frame_set].map(|_| tangents(&world, &corners, frame_set));
            if see_through {
                let depth = clip.iter().map(|c| c.z / c.w).sum::<f32>();
                blended.push((depth, clip, corners, index, face, frame));
                continue;
            }
            let surface = Surface {
                material: &material,
                images: model.images(),
                sets: sets.map(|s| s.is_some()),
                frame,
                face,
            };
            target.triangle(clip, &|b| shade.fragment(&surface, &corners, b), false);
        }
    }
    // See-through surfaces go over everything opaque, farthest first.
    blended.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, clip, corners, index, face, frame) in blended {
        let part = &model.parts()[index];
        let material = material_of(part);
        let surface = Surface {
            material: &material,
            images: model.images(),
            sets: [part.texcoords(0).is_some(), part.texcoords(1).is_some()],
            frame,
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

/// A triangle's tangent and bitangent: where U and V of UV set `set`
/// increase across it.
fn tangents(world: &[Vec3; 3], c: &[Corner; 3], set: usize) -> (Vec3, Vec3) {
    let (e1, e2) = (world[1] - world[0], world[2] - world[0]);
    let (d1, d2) = (c[1].uv[set] - c[0].uv[set], c[2].uv[set] - c[0].uv[set]);
    let det = d1.x * d2.y - d2.x * d1.y;
    if det.abs() < 1e-12 {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let t = (e1 * d2.y - e2 * d1.y) / det;
    let b = (e2 * d1.x - e1 * d2.x) / det;
    (t.normalize_or_zero(), b.normalize_or_zero())
}

/// A triangle corner's values, interpolated across it.
#[derive(Clone, Copy)]
struct Corner {
    normal: Vec3,
    /// UV sets 0 and 1, before any texture's transform.
    uv: [Vec2; 2],
    color: Vec4,
    world: Vec3,
}

struct Surface<'a> {
    material: &'a ModelMaterial,
    images: &'a [ModelImage],
    /// Which UV sets the part has.
    sets: [bool; 2],
    /// The triangle's tangent and bitangent, when it has UVs.
    frame: Option<(Vec3, Vec3)>,
    face: Vec3,
}

impl Surface<'_> {
    /// Texture `slot` at UVs `uv`, straight RGBA as stored.
    fn sample(&self, slot: TextureSlot, uv: &[Vec2; 2]) -> Option<[f32; 4]> {
        let t = self.material.texture(slot)?;
        let set = t.texcoord();
        if !self.sets.get(set).copied().unwrap_or(false) {
            return None;
        }
        let image = self.images.get(t.image())?;
        Some(image.sample(t.map(uv[set].to_array()), t.wrap()))
    }

    /// Texture `slot`'s colour in linear RGB, white without one.
    fn linear(&self, slot: TextureSlot, uv: &[Vec2; 2]) -> Vec4 {
        let Some(t) = self.material.texture(slot) else {
            return Vec4::ONE;
        };
        let set = t.texcoord();
        if !self.sets.get(set).copied().unwrap_or(false) {
            return Vec4::ONE;
        }
        self.images.get(t.image()).map_or(Vec4::ONE, |image| {
            Vec4::from(image.sample_linear(t.map(uv[set].to_array()), t.wrap()))
        })
    }
}

/// A shaded pixel: straight colour, coverage, and how much of what is
/// behind still shows through it per channel.
struct Fragment {
    color: Vec3,
    alpha: f32,
    through: Vec3,
}

struct Shade {
    light: Vec3,
    ambient: f32,
    lights: Vec<PlacedLight>,
    eye: Vec3,
}

impl Shade {
    /// The pixel at barycentric `b`, or `None` where an alpha mask cuts the
    /// surface away.
    fn fragment(&self, s: &Surface, c: &[Corner; 3], b: Vec3) -> Option<Fragment> {
        let mix = |f: fn(&Corner) -> Vec3| f(&c[0]) * b.x + f(&c[1]) * b.y + f(&c[2]) * b.z;
        let uv = [0, 1].map(|i| c[0].uv[i] * b.x + c[1].uv[i] * b.y + c[2].uv[i] * b.z);
        let material = s.material;
        let mut color = Vec4::from(material.base_color_factor())
            * (c[0].color * b.x + c[1].color * b.y + c[2].color * b.z)
            * s.linear(TextureSlot::BaseColor, &uv);
        match material.alpha_mode() {
            AlphaMode::Mask(cutoff) if color.w < cutoff => return None,
            AlphaMode::Opaque | AlphaMode::Mask(_) => color.w = 1.0,
            AlphaMode::Blend => {}
        }
        let glow =
            Vec3::from(material.emissive()) * s.linear(TextureSlot::Emissive, &uv).truncate();
        if material.unlit() {
            return Some(Fragment {
                color: neutral(color.truncate() + glow),
                alpha: color.w,
                through: Vec3::ZERO,
            });
        }
        let point = mix(|c| c.world);
        let view = (self.eye - point).normalize_or(Vec3::Z);
        let mut n = mix(|c| c.normal).normalize_or(s.face);
        if let (Some((t, bt)), Some(m)) = (s.frame, s.sample(TextureSlot::Normal, &uv)) {
            let scale = material.normal_texture().map_or(1.0, |(_, k)| k);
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
        // Both sides are lit alike: turn the normal towards the eye.
        if n.dot(view) < 0.0 {
            n = -n;
        }
        let mr = s
            .sample(TextureSlot::MetallicRoughness, &uv)
            .unwrap_or([1.0; 4]);
        let occlusion = s
            .sample(TextureSlot::Occlusion, &uv)
            .map_or(1.0, |o| 1.0 + material.occlusion_strength() * (o[0] - 1.0));
        let point_shade = shading::Point {
            base: color.truncate(),
            metallic: (material.metallic() * mr[2]).clamp(0.0, 1.0),
            roughness: (material.roughness() * mr[1]).clamp(0.0, 1.0),
            occlusion,
            normal: n,
            view,
            tangent: s.frame.map(|(t, _)| t).filter(|t| *t != Vec3::ZERO),
            layers: material.layers(),
            transmission: s
                .sample(TextureSlot::Transmission, &uv)
                .map_or(1.0, |t| t[0]),
            clearcoat: s.sample(TextureSlot::Clearcoat, &uv).map_or(1.0, |t| t[0]),
            sheen: s.linear(TextureSlot::SheenColor, &uv).truncate(),
        };
        let mut incoming = vec![(self.light, Vec3::splat(HEAD_LIGHT))];
        incoming.extend(self.lights.iter().filter_map(|placed| {
            let light = &placed.light;
            let (towards, distance) = match light.kind() {
                LightKind::Directional => (-placed.direction, 1.0),
                LightKind::Point | LightKind::Spot { .. } => {
                    let d = placed.position - point;
                    (d.normalize_or_zero(), d.length())
                }
            };
            let falloff = light.falloff(distance, (-towards).dot(placed.direction));
            (falloff > 0.0).then(|| {
                (
                    towards,
                    Vec3::from(light.color()) * light.intensity() * falloff,
                )
            })
        }));
        let lit = shading::shade(&point_shade, self.ambient, &incoming);
        Some(Fragment {
            color: neutral(lit.color + glow),
            alpha: color.w,
            through: lit.through,
        })
    }
}

/// Khronos PBR Neutral tone mapping: colours under about 0.76 stay as they
/// are, brighter ones roll off towards white instead of clipping.
fn neutral(color: Vec3) -> Vec3 {
    const START: f32 = 0.8 - 0.04;
    const DESATURATION: f32 = 0.15;
    let x = color.min_element();
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let color = color - Vec3::splat(offset);
    let peak = color.max_element();
    if peak < START {
        return color;
    }
    let d = 1.0 - START;
    let new_peak = 1.0 - d * d / (peak + d - START);
    let color = color * (new_peak / peak);
    let g = 1.0 - 1.0 / (DESATURATION * (peak - new_peak) + 1.0);
    color.lerp(Vec3::splat(new_peak), g)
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
    fn triangle(
        &mut self,
        clip: [Vec4; 3],
        fragment: &dyn Fn(Vec3) -> Option<Fragment>,
        blend: bool,
    ) {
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
                let Some(f) = fragment(q / (q.x + q.y + q.z)) else {
                    continue;
                };
                if blend {
                    // Each channel keeps the share of what is behind that is
                    // neither covered nor blocked by the surface.
                    let a = f.alpha.clamp(0.0, 1.0);
                    let keep = Vec3::ONE - (Vec3::ONE - f.through.clamp(Vec3::ZERO, Vec3::ONE)) * a;
                    let old = self.color[i];
                    let coverage = 1.0 - (keep.x + keep.y + keep.z) / 3.0;
                    self.color[i] = (f.color * a + old.truncate() * keep)
                        .extend(coverage + old.w * (1.0 - coverage));
                } else {
                    self.depth[i] = z;
                    self.color[i] = f.color.extend(1.0);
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
