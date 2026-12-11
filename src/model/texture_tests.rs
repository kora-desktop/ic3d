use super::*;

#[test]
fn transforms_scale_then_rotate_then_offset() {
    let t =
        ModelTexture::new(0, 1).with_transform([1.0, 0.0], std::f32::consts::FRAC_PI_2, [2.0, 2.0]);
    let [u, v] = t.map([1.0, 0.0]);
    assert!((u - 1.0).abs() < 1e-5 && (v + 2.0).abs() < 1e-5, "{u} {v}");
    assert_eq!(t.texcoord(), 1);
    assert_eq!(ModelTexture::new(0, 0).map([0.3, 0.7]), [0.3, 0.7]);
}
