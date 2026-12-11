use super::super::tests::fixture;
use super::super::*;
use glam::Vec3;

fn model() -> Model {
    Model::load(&fixture("extensions.gltf")).unwrap()
}

#[test]
fn morph_weights_follow_the_animation() {
    let model = model();
    assert!(model.posed_mesh(0, None).is_none());
    let half = model.posed_mesh(0, Some((0, 0.5))).unwrap();
    assert_eq!(half.vertices()[2].pos, [0.0, 1.0, 0.5]);
    let end = model.posed_mesh(0, Some((0, 1.0))).unwrap();
    assert_eq!(end.vertices()[2].pos, [0.0, 1.0, 1.0]);
}

#[test]
fn pointers_animate_materials_visibility_and_lights() {
    let model = model();
    assert!(model.unsupported().is_empty(), "{:?}", model.unsupported());
    assert_eq!(model.materials_at(None)[0].base_color_factor(), [1.0; 4]);
    let half = model.materials_at(Some((0, 0.5)))[0].base_color_factor();
    assert_eq!(half, [0.5, 0.0, 0.5, 1.0]);
    assert_eq!(model.part_visibility(Some((0, 0.0))), [true, true]);
    assert_eq!(model.part_visibility(Some((0, 1.0))), [true, false]);
    let lights = model.placed_lights(Some((0, 0.5)));
    assert_eq!(lights.len(), 1);
    assert_eq!(lights[0].light.intensity(), 3.0);
    assert_eq!(lights[0].light.color(), [1.0, 0.5, 0.25]);
    assert_eq!(lights[0].light.range(), Some(10.0));
    assert_eq!(lights[0].position, Vec3::new(0.0, 0.0, 3.0));
    assert_eq!(model.lights()[0].name(), "bulb");
}

#[test]
fn a_file_camera_looks_down_its_node() {
    let model = model();
    assert_eq!(model.cameras().len(), 1);
    assert_eq!(model.cameras()[0].name(), "front");
    let view = model.camera_view(0, None).unwrap();
    assert_eq!(view.transform_point3(Vec3::ZERO), Vec3::new(0.0, 0.0, -5.0));
    assert!(model.camera_view(1, None).is_none());
}

#[test]
fn animated_texture_transforms_and_strength_apply() {
    let mut material = ModelMaterial::default()
        .with_base_color_texture(ModelTexture::new(0, 0), [1.0; 4])
        .with_emissive([1.0, 1.0, 1.0], None);
    material.animate(
        MaterialProperty::TextureOffset(TextureSlot::BaseColor),
        &[0.25, 0.0],
    );
    material.animate(MaterialProperty::EmissiveStrength, &[3.0]);
    material.animate(MaterialProperty::Roughness, &[0.1]);
    assert_eq!(
        material.base_color_texture().unwrap().map([0.0, 0.0]),
        [0.25, 0.0]
    );
    assert_eq!(material.emissive(), [3.0; 3]);
    assert_eq!(material.roughness(), 0.1);
}
