use super::*;

#[test]
fn texture_builds_its_mip_chain() {
    let texture = MaterialTexture::new(vec![200; 8 * 4 * 4], 8, 4);
    assert_eq!(texture.size(), (8, 4));
    // 8×4, 4×2, 2×1, 1×1.
    assert_eq!(texture.level_count(), 4);
    assert_eq!(texture.levels[1].len(), 4 * 2 * 4);
    assert_eq!(texture.levels[3], vec![200; 4]);
}

#[test]
fn mips_average_blocks() {
    // A 2×2 of black, white, white, black.
    let rgba = [
        0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255,
    ]
    .to_vec();
    let texture = MaterialTexture::new(rgba, 2, 2);
    assert_eq!(texture.levels[1], vec![128, 128, 128, 255]);
}

#[test]
fn wrong_sized_texture_is_white() {
    let texture = MaterialTexture::new(vec![0; 7], 2, 2);
    assert_eq!(texture.size(), (1, 1));
    assert_eq!(texture.levels[0], vec![255; 4]);
}

#[test]
fn material_uniforms_carry_the_cutoff() {
    let m = Material::new([0.5, 0.25, 1.0, 1.0]).with_alpha_cutoff(0.5);
    let u = m.uniforms();
    assert_eq!(u.base_color, [0.5, 0.25, 1.0, 1.0]);
    assert_eq!(u.params[0], 0.5);
    assert_eq!(Material::default().uniforms().params[0], -1.0);
}

#[test]
fn uniforms_match_the_wgsl_size() {
    assert_eq!(std::mem::size_of::<MaterialUniforms>(), 400);
}

#[test]
fn pbr_values_reach_the_uniforms() {
    let m = Material::new([1.0; 4])
        .with_finish(1.0, 0.25)
        .with_emissive([0.5, 0.0, 0.0])
        .with_transmission(0.75, 1.33, 0.5)
        .with_clearcoat(1.0, 0.1)
        .with_sheen([0.2, 0.3, 0.4], 0.6, 0.9);
    assert_eq!(m.finish(), (1.0, 0.25));
    assert_eq!(m.emissive(), [0.5, 0.0, 0.0]);
    let u = m.uniforms();
    assert_eq!(u.finish, [1.0, 0.25, 0.75, 1.33]);
    assert_eq!(u.emissive, [0.5, 0.0, 0.0, 0.0]);
    assert_eq!(u.uv[0], [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(u.coat, [1.0, 0.1, 0.6, 0.5]);
    assert_eq!(u.sheen, [0.2, 0.3, 0.4, 0.9]);
    // A plain material is a rough dielectric.
    assert_eq!(Material::default().finish(), (0.0, 1.0));
}

#[test]
fn texture_slots_carry_their_uv_transform() {
    let t = MaterialTexture::new(vec![255; 4], 1, 1).with_transform([0.5, 0.25], 0.0, [2.0, 3.0]);
    assert_eq!(t.map([1.0, 1.0]), [2.5, 3.25]);
    let m = Material::default().with_texture(MaterialSlot::Normal, t);
    let u = m.uniforms();
    // Row 0 of the normal slot (index 2) is marked present.
    assert_eq!(u.uv[4], [2.0, 0.0, 0.5, 1.0]);
    assert_eq!(u.uv[5], [0.0, 3.0, 0.25, 0.0]);
    assert!(m.texture(MaterialSlot::Normal).is_some());
    assert!(m.base_color_texture().is_none());
}

#[test]
fn layers_reach_the_uniforms() {
    let m = Material::default()
        .with_specular_color([0.5, 0.6, 0.7])
        .with_volume(2.0, [0.9, 0.1, 0.1], 4.0)
        .with_film(1.4, 500.0)
        .with_anisotropy(0.5, 1.0)
        .with_normal_scale(0.5)
        .with_occlusion_strength(0.25)
        .with_unlit(true)
        .with_blend(true);
    let u = m.uniforms();
    assert_eq!(u.specular_color, [0.5, 0.6, 0.7, 2.0]);
    assert_eq!(u.attenuation, [0.9, 0.1, 0.1, 4.0]);
    assert_eq!(u.film, [1.4, 500.0, 0.5, 1.0]);
    assert_eq!(u.params, [-1.0, 0.5, 0.25, 1.0]);
    assert_eq!(u.emissive[3], 1.0);
    assert!(m.blend());
    // A clear volume has no attenuation distance.
    let clear = Material::default().with_volume(1.0, [1.0; 3], f32::INFINITY);
    assert_eq!(clear.uniforms().attenuation[3], 0.0);
}
