use super::super::tests::fixture;
use super::*;

fn pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

#[test]
fn thumbnail_draws_the_model_over_the_background() {
    let model = Model::load(&fixture("cube.obj")).unwrap();
    let options = RasterOptions {
        width: 64,
        height: 48,
        background: [10, 20, 30, 255],
        ..RasterOptions::default()
    };
    let rgba = thumbnail(&model, &options);
    assert_eq!(rgba.len(), 64 * 48 * 4);
    assert_eq!(pixel(&rgba, 64, 0, 0), [10, 20, 30, 255]);
    let center = pixel(&rgba, 64, 32, 24);
    assert_ne!(center, [10, 20, 30, 255]);
    assert_eq!(center[3], 255);
}

#[test]
fn the_nearer_surface_wins() {
    // Looking down from the top, the cube's red top hides its grey bottom.
    let model = Model::load(&fixture("cube.obj")).unwrap();
    let b = model.bounds();
    let camera = OrbitCamera::new()
        .framing(b.center(), b.radius())
        .looking(crate::camera::ViewDirection::Top);
    let rgba = render(&model, &camera, &RasterOptions::default());
    let [r, g, b, _] = pixel(&rgba, 256, 128, 128);
    assert!(r > 100 && g < 20 && b < 20, "{r} {g} {b}");
}

#[test]
fn a_model_behind_the_eye_draws_nothing() {
    let model = Model::load(&fixture("tetra.stl")).unwrap();
    let mut camera = OrbitCamera::new().framing(Vec3::new(0.0, 0.0, 100.0), 1.0);
    camera.zoom(0.02);
    let options = RasterOptions {
        width: 8,
        height: 8,
        ..RasterOptions::default()
    };
    let rgba = render(&model, &camera, &options);
    assert!(rgba.chunks_exact(4).all(|p| p == [0, 0, 0, 0]));
}
