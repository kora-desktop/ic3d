//! A model's materials and lights as the GPU pipeline draws them, shaded by
//! [`MATERIAL_PBR_WGSL`](crate::MATERIAL_PBR_WGSL) as the CPU rasteriser
//! shades its stills.

use super::{AlphaMode, LightKind, Model, ModelMaterial, PlacedLight, TextureSlot, Wrap};
use crate::pipeline::gpu_types::{
    GpuLight, LIGHT_TYPE_DIRECTIONAL, LIGHT_TYPE_POINT, LIGHT_TYPE_SPOT,
};
use crate::pipeline::material::{Material, MaterialSlot, MaterialTexture};
use iced::wgpu::AddressMode;

/// Which GPU slot each of the model's texture slots fills.
const SLOTS: [(TextureSlot, MaterialSlot); 8] = [
    (TextureSlot::BaseColor, MaterialSlot::BaseColor),
    (
        TextureSlot::MetallicRoughness,
        MaterialSlot::MetallicRoughness,
    ),
    (TextureSlot::Normal, MaterialSlot::Normal),
    (TextureSlot::Occlusion, MaterialSlot::Occlusion),
    (TextureSlot::Emissive, MaterialSlot::Emissive),
    (TextureSlot::Transmission, MaterialSlot::Transmission),
    (TextureSlot::Clearcoat, MaterialSlot::Clearcoat),
    (TextureSlot::SheenColor, MaterialSlot::Sheen),
];

impl Model {
    /// Each of [`Model::materials_at`] as a GPU [`Material`], with its
    /// textures' mip chains built once per image. Upload them with
    /// [`RenderPipeline3D::upload_material`](crate::RenderPipeline3D::upload_material).
    #[must_use]
    pub fn gpu_materials(&self, pose: Option<(usize, f32)>) -> Vec<Material> {
        let mut images: Vec<Option<MaterialTexture>> = vec![None; self.images().len()];
        self.materials_at(pose)
            .iter()
            .map(|m| {
                gpu_material(m, &mut |index| {
                    let image = self.images().get(index)?;
                    Some(
                        images[index]
                            .get_or_insert_with(|| {
                                MaterialTexture::new(
                                    image.rgba().to_vec(),
                                    image.width(),
                                    image.height(),
                                )
                            })
                            .clone(),
                    )
                })
            })
            .collect()
    }

    /// The UV set a part's GPU mesh should carry for `material`: the GPU
    /// reads one set, so the base colour's, or else the one most of its
    /// textures name.
    pub(crate) fn gpu_uv_set(material: &ModelMaterial) -> usize {
        if let Some(t) = material.texture(TextureSlot::BaseColor) {
            return t.texcoord().min(1);
        }
        let mut counts = [0_usize; 2];
        for (slot, _) in SLOTS {
            if let Some(t) = material.texture(slot) {
                counts[t.texcoord().min(1)] += 1;
            }
        }
        usize::from(counts[1] > counts[0])
    }
}

/// `material` for the GPU, its textures from `image`.
fn gpu_material(
    material: &ModelMaterial,
    image: &mut dyn FnMut(usize) -> Option<MaterialTexture>,
) -> Material {
    let l = material.layers();
    let mut out = Material::new(material.base_color_factor())
        .with_finish(material.metallic(), material.roughness())
        .with_emissive(material.emissive())
        .with_double_sided(true)
        .with_unlit(material.unlit())
        .with_occlusion_strength(material.occlusion_strength())
        .with_normal_scale(material.normal_texture().map_or(1.0, |(_, k)| k))
        .with_transmission(l.transmission, l.ior, l.specular)
        .with_specular_color(l.specular_color)
        .with_volume(l.thickness, l.attenuation_color, l.attenuation_distance)
        .with_clearcoat(l.clearcoat, l.clearcoat_roughness)
        .with_sheen(l.sheen_color, l.sheen_roughness, l.iridescence)
        .with_film(l.iridescence_ior, l.iridescence_thickness)
        .with_anisotropy(l.anisotropy, l.anisotropy_rotation)
        .with_scatter(l.scatter, l.scatter_color);
    match material.alpha_mode() {
        AlphaMode::Opaque => {}
        AlphaMode::Mask(cutoff) => out = out.with_alpha_cutoff(cutoff),
        AlphaMode::Blend => out = out.with_blend(true),
    }
    if l.transmission > 0.0 {
        out = out.with_blend(true);
    }
    // The GPU mesh carries one UV set. A map on another (most often
    // occlusion baked on a second set) is left out, as its absence is
    // neutral; a colour is read at the set there is, as its absence is not.
    let set = Model::gpu_uv_set(material);
    for (slot, gpu_slot) in SLOTS {
        let Some(t) = material
            .texture(slot)
            .filter(|t| t.texcoord().min(1) == set || gpu_slot.is_color())
        else {
            continue;
        };
        let Some(texture) = image(t.image()) else {
            continue;
        };
        let (offset, rotation, scale) = t.transform();
        let [u, v] = t.wrap().map(address);
        out = out.with_texture(
            gpu_slot,
            texture
                .with_address(u, v)
                .with_transform(offset, rotation, scale),
        );
    }
    out
}

fn address(wrap: Wrap) -> AddressMode {
    match wrap {
        Wrap::Repeat => AddressMode::Repeat,
        Wrap::MirroredRepeat => AddressMode::MirrorRepeat,
        Wrap::ClampToEdge => AddressMode::ClampToEdge,
    }
}

impl PlacedLight {
    /// This light for the GPU pipeline's lights array, falling off as
    /// `material_shade` expects.
    #[must_use]
    pub fn to_gpu_light(&self) -> GpuLight {
        let light = &self.light;
        let (light_type, inner, outer) = match light.kind() {
            LightKind::Directional => (LIGHT_TYPE_DIRECTIONAL, 1.0, 1.0),
            LightKind::Point => (LIGHT_TYPE_POINT, 1.0, 1.0),
            LightKind::Spot { inner, outer } => (LIGHT_TYPE_SPOT, inner.cos(), outer.cos()),
        };
        GpuLight {
            shadow_projection: [[0.0; 4]; 4],
            direction: self.direction.to_array(),
            light_type,
            color: light.color(),
            intensity: light.intensity(),
            position: self.position.to_array(),
            range: light.range().unwrap_or(0.0),
            inner_cone_cos: inner,
            outer_cone_cos: outer,
            _pad: [0.0; 2],
        }
    }
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;
