use super::*;
use crate::model::{LightKind, ModelLight, ModelTexture};
use glam::Vec3;

#[test]
fn spot_lights_carry_their_cone_and_range() {
    let light = ModelLight::new(
        "spot",
        LightKind::Spot {
            inner: 0.0,
            outer: 0.5,
        },
    )
    .with_color([1.0, 0.5, 0.25], 3.0)
    .with_range(Some(10.0));
    let placed = PlacedLight {
        light,
        position: Vec3::new(1.0, 2.0, 3.0),
        direction: Vec3::NEG_Z,
    };
    let gpu = placed.to_gpu_light();
    assert_eq!(gpu.light_type, LIGHT_TYPE_SPOT);
    assert_eq!(gpu.color, [1.0, 0.5, 0.25]);
    assert_eq!(gpu.intensity, 3.0);
    assert_eq!(gpu.position, [1.0, 2.0, 3.0]);
    assert_eq!(gpu.direction, [0.0, 0.0, -1.0]);
    assert_eq!(gpu.range, 10.0);
    assert_eq!(gpu.inner_cone_cos, 1.0);
    assert!((gpu.outer_cone_cos - 0.5_f32.cos()).abs() < 1e-6);
}

#[test]
fn unlimited_lights_have_no_range() {
    let placed = PlacedLight {
        light: ModelLight::new("sun", LightKind::Directional),
        position: Vec3::ZERO,
        direction: Vec3::NEG_Y,
    };
    let gpu = placed.to_gpu_light();
    assert_eq!(gpu.light_type, LIGHT_TYPE_DIRECTIONAL);
    assert_eq!(gpu.range, 0.0);
}

#[test]
fn materials_keep_their_textures_and_modes() {
    let normal = ModelTexture::new(0, 0).with_transform([0.5, 0.0], 0.0, [2.0, 2.0]);
    let model = ModelMaterial::new("m", [0.5, 0.5, 0.5, 1.0])
        .with_texture(TextureSlot::MetallicRoughness, ModelTexture::new(0, 0))
        .with_normal_texture(normal, 0.5)
        .with_alpha_mode(AlphaMode::Mask(0.4));
    let image = MaterialTexture::new(vec![255; 4], 1, 1);
    let gpu = gpu_material(&model, &mut |_| Some(image.clone()));
    assert!(gpu.texture(MaterialSlot::MetallicRoughness).is_some());
    assert!(gpu.texture(MaterialSlot::BaseColor).is_none());
    let mapped = gpu.texture(MaterialSlot::Normal).map(|t| t.map([1.0, 1.0]));
    assert_eq!(mapped, Some([2.5, 2.0]));
    assert_eq!(gpu.alpha_cutoff(), Some(0.4));
    assert!(gpu.double_sided());
    assert!(!gpu.blend());
    let second = model
        .clone()
        .with_texture(TextureSlot::Occlusion, ModelTexture::new(0, 1));
    let gpu = gpu_material(&second, &mut |_| Some(image.clone()));
    assert!(gpu.texture(MaterialSlot::Occlusion).is_none());
    let blended = gpu_material(&model.with_alpha_mode(AlphaMode::Blend), &mut |_| None);
    assert!(blended.blend());
}

#[test]
fn the_uv_set_follows_most_textures() {
    let base = ModelMaterial::new("m", [1.0; 4]);
    assert_eq!(Model::gpu_uv_set(&base), 0);
    let second = base
        .clone()
        .with_texture(TextureSlot::Occlusion, ModelTexture::new(0, 1));
    assert_eq!(Model::gpu_uv_set(&second), 1);
    let mixed = second
        .clone()
        .with_texture(TextureSlot::MetallicRoughness, ModelTexture::new(0, 0))
        .with_normal_texture(ModelTexture::new(0, 0), 1.0);
    assert_eq!(Model::gpu_uv_set(&mixed), 0);
    // The base colour's set wins.
    let based = second.with_base_color_texture(ModelTexture::new(0, 0), [1.0; 4]);
    assert_eq!(Model::gpu_uv_set(&based), 0);
}

#[test]
fn wraps_map_to_address_modes() {
    assert_eq!(address(Wrap::Repeat), AddressMode::Repeat);
    assert_eq!(address(Wrap::MirroredRepeat), AddressMode::MirrorRepeat);
    assert_eq!(address(Wrap::ClampToEdge), AddressMode::ClampToEdge);
}
