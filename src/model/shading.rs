//! Physically based shading for the CPU rasteriser: the glTF metal-rough
//! model with its extension layers, lit by a neutral studio environment, a
//! light near the eye and the file's lights.
//!
//! It follows the glTF sample viewer's BRDF (GGX with Smith visibility,
//! Lambert diffuse, Schlick Fresnel) with cheap stand-ins where a still does
//! not need the full cost: the environment is analytic and its blur by
//! roughness approximated, the split-sum term is Karis's fit, transmission
//! shows what is behind unbent, and sheen and iridescence use fitted curves.

use glam::{Vec2, Vec3};
use std::f32::consts::{FRAC_1_PI, PI, TAU};

/// The extension layers' values, each off by default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialLayers {
    /// Index of refraction (`KHR_materials_ior`), 1.5 by default.
    pub ior: f32,
    /// Strength of the dielectric reflection (`KHR_materials_specular`).
    pub specular: f32,
    /// Colour of the dielectric reflection, linear RGB.
    pub specular_color: [f32; 3],
    /// How much light passes through (`KHR_materials_transmission`).
    pub transmission: f32,
    /// Thickness of the volume behind the surface (`KHR_materials_volume`).
    pub thickness: f32,
    /// The colour white light turns after `attenuation_distance`.
    pub attenuation_color: [f32; 3],
    /// The distance light travels before it is `attenuation_color`.
    pub attenuation_distance: f32,
    /// How far colours split when refracted (`KHR_materials_dispersion`).
    pub dispersion: f32,
    /// Strength of a clear lacquer layer (`KHR_materials_clearcoat`).
    pub clearcoat: f32,
    /// The lacquer's roughness.
    pub clearcoat_roughness: f32,
    /// Colour of a cloth-like sheen at grazing angles (`KHR_materials_sheen`).
    pub sheen_color: [f32; 3],
    /// The sheen's roughness.
    pub sheen_roughness: f32,
    /// Strength of a thin-film rainbow (`KHR_materials_iridescence`).
    pub iridescence: f32,
    /// The film's index of refraction.
    pub iridescence_ior: f32,
    /// The film's thickness in nanometres.
    pub iridescence_thickness: f32,
    /// How much highlights stretch along the surface (`KHR_materials_anisotropy`).
    pub anisotropy: f32,
    /// The stretch's direction, radians from the tangent.
    pub anisotropy_rotation: f32,
    /// Share of the light that enters the surface and scatters back out
    /// (`KHR_materials_scatter` with transmission), 0 to 1.
    pub scatter: f32,
    /// The colour light comes back out in, linear RGB.
    pub scatter_color: [f32; 3],
}

impl Default for MaterialLayers {
    fn default() -> Self {
        Self {
            ior: 1.5,
            specular: 1.0,
            specular_color: [1.0; 3],
            transmission: 0.0,
            thickness: 0.0,
            attenuation_color: [1.0; 3],
            attenuation_distance: f32::INFINITY,
            dispersion: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
            sheen_color: [0.0; 3],
            sheen_roughness: 0.0,
            iridescence: 0.0,
            iridescence_ior: 1.3,
            iridescence_thickness: 400.0,
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            scatter: 0.0,
            scatter_color: [1.0; 3],
        }
    }
}

/// One point of a surface, ready to light.
pub(crate) struct Point {
    pub base: Vec3,
    pub metallic: f32,
    pub roughness: f32,
    pub occlusion: f32,
    /// Unit normal, facing the eye.
    pub normal: Vec3,
    /// Unit vector to the eye.
    pub view: Vec3,
    /// Unit tangent along U, when the surface has UVs.
    pub tangent: Option<Vec3>,
    pub layers: MaterialLayers,
    /// Multiplies `layers.transmission` and `layers.clearcoat` and
    /// `layers.sheen_color` where the file gives textures for them.
    pub transmission: f32,
    pub clearcoat: f32,
    pub sheen: Vec3,
}

/// What a point sends to the eye, and the share of what is behind it that
/// still shows through, per channel.
pub(crate) struct Shaded {
    pub color: Vec3,
    pub through: Vec3,
}

/// A light reaching a point: unit direction towards it and its radiance.
pub(crate) type Incoming = (Vec3, Vec3);

/// The neutral studio around every model: a bright sky over a darker floor
/// and one soft key light, blurred as `roughness` asks.
pub(crate) fn environment(dir: Vec3, roughness: f32) -> Vec3 {
    let r = roughness.clamp(0.0, 1.0);
    let w = 0.15 + 0.85 * r;
    let t = smoothstep(-w, w, dir.y);
    let sky = Vec3::new(0.62, 0.64, 0.68).lerp(Vec3::splat(0.85), t.powi(2));
    let floor = Vec3::splat(0.22);
    let key_dir = Vec3::new(-0.45, 0.75, 0.5).normalize();
    let p = 2.0 + 120.0 * (1.0 - r).powi(3);
    let key = dir.dot(key_dir).max(0.0).powf(p) * (p + 2.0) / (TAU * 6.0);
    floor.lerp(sky, t) + Vec3::splat(key)
}

/// Light on `p`: the environment, scaled by `ambient`, and `lights`.
pub(crate) fn shade(p: &Point, ambient: f32, lights: &[Incoming]) -> Shaded {
    let n = p.normal;
    let v = p.view;
    let n_v = n.dot(v).clamp(1e-4, 1.0);
    let rough = p.roughness.clamp(0.03, 1.0);
    let l = &p.layers;

    // Dielectric reflection from the IOR and the specular extension.
    let f0_ior = ((l.ior - 1.0) / (l.ior + 1.0)).powi(2);
    let f0_dielectric = (Vec3::from(l.specular_color) * f0_ior).min(Vec3::ONE) * l.specular;
    let mut f0 = f0_dielectric.lerp(p.base, p.metallic);
    let f90 = Vec3::splat(l.specular).lerp(Vec3::ONE, p.metallic);
    if l.iridescence > 0.0 {
        f0 = f0.lerp(
            thin_film(n_v, l.iridescence_ior, l.iridescence_thickness, f0),
            l.iridescence,
        );
    }

    // Anisotropy bends the reflection along the stretched direction.
    let mut reflect_n = n;
    let mut reflect_rough = rough;
    if let (Some(t), true) = (p.tangent, l.anisotropy.abs() > 1e-3) {
        let b0 = n.cross(t);
        let (s, c) = l.anisotropy_rotation.sin_cos();
        let t = (t * c + b0 * s).normalize_or(t);
        let b = n.cross(t);
        let strength = l.anisotropy.clamp(-1.0, 1.0);
        let along = if strength >= 0.0 { b } else { t };
        let stretched = along.cross(v).cross(along).normalize_or(n);
        let bend = strength.abs() * (1.0 - rough).max(0.2);
        reflect_n = n.lerp(stretched, bend).normalize_or(n);
        reflect_rough = (rough + strength.abs() * 0.3).min(1.0);
    }
    let reflected = (2.0 * v.dot(reflect_n) * reflect_n - v).normalize_or(n);

    let ab = env_brdf(n_v, reflect_rough);
    let specular_albedo = f0 * ab.x + f90 * ab.y;
    let fresnel = schlick(f0, f90, n_v);
    let diffuse_color = p.base * (1.0 - p.metallic);
    let transmission = (l.transmission * p.transmission).clamp(0.0, 1.0) * (1.0 - p.metallic);

    let irradiance = environment(n, 1.0) * ambient;
    let mut color = environment(reflected, reflect_rough) * ambient * specular_albedo * p.occlusion;
    let scatter = l.scatter.clamp(0.0, 1.0) * (1.0 - p.metallic);
    let diffuse_share = (Vec3::ONE - fresnel) * (1.0 - transmission) * (1.0 - scatter);
    color += diffuse_color * irradiance * diffuse_share * p.occlusion;
    if scatter > 0.0 {
        color += subsurface(p, scatter, fresnel, irradiance, lights);
    }
    for &(dir, radiance) in lights {
        let n_l = n.dot(dir);
        if n_l <= 0.0 {
            continue;
        }
        let h = (dir + v).normalize_or(n);
        let f = schlick(f0, f90, v.dot(h).max(0.0));
        let spec = f * ggx(n.dot(h), n_v, n_l, rough);
        let diffuse =
            (Vec3::ONE - f) * diffuse_color * FRAC_1_PI * (1.0 - transmission) * (1.0 - scatter);
        color += (diffuse + spec) * radiance * n_l;
    }

    // Light from behind, tinted by the surface and its volume.
    let mut through = Vec3::ZERO;
    if transmission > 0.0 {
        let mut tint = p.base;
        if l.thickness > 0.0 && l.attenuation_distance.is_finite() {
            let k = l.thickness / l.attenuation_distance.max(1e-6);
            tint *= Vec3::from(l.attenuation_color)
                .max(Vec3::splat(1e-4))
                .powf(k);
        }
        through = tint * (Vec3::ONE - fresnel) * transmission;
        // A rough surface frosts: some of the room's light spreads through it.
        color += tint * irradiance * transmission * rough * 0.5;
    }

    // Sheen over the base, as cloth catches light at grazing angles.
    let sheen = Vec3::from(l.sheen_color) * p.sheen;
    if sheen.max_element() > 0.0 {
        let sr = l.sheen_roughness.clamp(0.07, 1.0);
        let grazing = (1.0 - n_v).powf(1.0 + 4.0 * (1.0 - sr));
        let albedo = 0.1 + 0.6 * grazing + 0.2 * sr;
        let scale = 1.0 - sheen.max_element() * (0.25 + 0.3 * sr);
        color = color * scale + sheen * irradiance * albedo * p.occlusion;
        through *= scale;
        for &(dir, radiance) in lights {
            let n_l = n.dot(dir).max(0.0);
            color += sheen * radiance * n_l * albedo * FRAC_1_PI;
        }
    }

    // A clear lacquer on top reflects and dims what is under it.
    let coat = (l.clearcoat * p.clearcoat).clamp(0.0, 1.0);
    if coat > 0.0 {
        let cr = l.clearcoat_roughness.clamp(0.03, 1.0);
        let fc = schlick(Vec3::splat(0.04), Vec3::ONE, n_v).x * coat;
        let coat_ab = env_brdf(n_v, cr);
        let coat_reflected = (2.0 * n_v * n - v).normalize_or(n);
        color = color * (1.0 - fc)
            + environment(coat_reflected, cr) * ambient * (0.04 * coat_ab.x + coat_ab.y) * coat;
        through *= 1.0 - fc;
        for &(dir, radiance) in lights {
            let n_l = n.dot(dir);
            if n_l <= 0.0 {
                continue;
            }
            let h = (dir + v).normalize_or(n);
            let f = schlick(Vec3::splat(0.04), Vec3::ONE, v.dot(h).max(0.0)).x;
            color += Vec3::splat(f * ggx(n.dot(h), n_v, n_l, cr) * coat * n_l) * radiance;
        }
    }
    Shaded { color, through }
}

/// Light that enters a scattering surface and comes back out in its scatter
/// colour: diffuse light wrapped past the terminator, and light from behind
/// glowing through where the surface faces away from it.
fn subsurface(
    p: &Point,
    scatter: f32,
    fresnel: Vec3,
    irradiance: Vec3,
    lights: &[Incoming],
) -> Vec3 {
    let tint = Vec3::from(p.layers.scatter_color) * scatter;
    let mut color = tint * irradiance * (Vec3::ONE - fresnel) * p.occlusion;
    for &(dir, radiance) in lights {
        let wrapped = ((p.normal.dot(dir) + SCATTER_WRAP) / (1.0 + SCATTER_WRAP)).max(0.0);
        let behind = p.view.dot(-dir).max(0.0).powi(4) * 0.5;
        color += tint * radiance * (wrapped * FRAC_1_PI + behind);
    }
    color
}

/// How far past the terminator scattered light reaches, as a share of a
/// quarter turn.
const SCATTER_WRAP: f32 = 0.5;

/// GGX distribution times Smith height-correlated visibility.
fn ggx(n_h: f32, n_v: f32, n_l: f32, roughness: f32) -> f32 {
    let a2 = (roughness * roughness).powi(2);
    let d = n_h * n_h * (a2 - 1.0) + 1.0;
    let distribution = a2 / (PI * d * d).max(1e-8);
    let gv = n_l * (n_v * n_v * (1.0 - a2) + a2).sqrt();
    let gl = n_v * (n_l * n_l * (1.0 - a2) + a2).sqrt();
    let visibility = 0.5 / (gv + gl).max(1e-6);
    distribution * visibility
}

fn schlick(f0: Vec3, f90: Vec3, cos: f32) -> Vec3 {
    f0 + (f90 - f0) * (1.0 - cos).clamp(0.0, 1.0).powi(5)
}

/// Karis's fit of the split-sum scale and bias for the environment.
fn env_brdf(n_v: f32, roughness: f32) -> Vec2 {
    let r = roughness * Vec2::new(-1.0, -0.0275) + Vec2::new(1.0, 0.0425);
    let (c, d) = (roughness * -0.572 + 1.04, roughness * 0.022 - 0.04);
    let a004 = (r.x * r.x).min((-9.28 * n_v).exp2()) * r.x + r.y;
    Vec2::new(-1.04 * a004 + c, 1.04 * a004 + d)
}

/// A thin film's reflection colour: light reflected off its top and bottom
/// adds or cancels by wavelength (red, green, blue).
fn thin_film(n_v: f32, film_ior: f32, thickness: f32, f0: Vec3) -> Vec3 {
    let eta = film_ior.max(1.0);
    let cos_t = (1.0 - (1.0 - n_v * n_v) / (eta * eta)).max(0.0).sqrt();
    let path = 2.0 * eta * thickness * cos_t;
    let wave = |lambda: f32| 0.5 - 0.5 * (TAU * path / lambda).cos();
    let film = Vec3::new(wave(650.0), wave(540.0), wave(450.0));
    let strength = f0.max_element().max(0.04);
    (film * (strength * 2.0 + 0.1)).min(Vec3::ONE)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A spec-gloss material's base colour and metallic factor, by Khronos's
/// conversion to metal-rough.
pub(crate) fn from_specular_glossiness(diffuse: Vec3, specular: Vec3) -> (Vec3, f32) {
    const DIELECTRIC: f32 = 0.04;
    let brightness = |c: Vec3| (0.299 * c.x * c.x + 0.587 * c.y * c.y + 0.114 * c.z * c.z).sqrt();
    let one_minus = 1.0 - specular.max_element();
    let (d, s) = (brightness(diffuse), brightness(specular));
    let metallic = if s < DIELECTRIC {
        0.0
    } else {
        let b = d * one_minus / (1.0 - DIELECTRIC) + s - 2.0 * DIELECTRIC;
        let c = DIELECTRIC - s;
        let disc = (b * b - 4.0 * DIELECTRIC * c).max(0.0);
        ((-b + disc.sqrt()) / (2.0 * DIELECTRIC)).clamp(0.0, 1.0)
    };
    let from_diffuse = diffuse * one_minus / (1.0 - DIELECTRIC) / (1.0 - metallic).max(1e-4);
    let from_specular =
        (specular - Vec3::splat(DIELECTRIC * (1.0 - metallic))) / metallic.max(1e-4);
    let base = from_diffuse
        .lerp(from_specular, metallic * metallic)
        .clamp(Vec3::ZERO, Vec3::ONE);
    (base, metallic)
}

#[cfg(test)]
#[path = "shading_tests.rs"]
mod tests;
