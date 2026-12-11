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
    assert_eq!(std::mem::size_of::<MaterialUniforms>(), 32);
}
