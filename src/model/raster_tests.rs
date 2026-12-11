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
    assert!(
        r > 100 && u16::from(r) > 2 * u16::from(g.max(b)),
        "{r} {g} {b}"
    );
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

#[test]
fn textures_and_vertex_colours_are_drawn() {
    // The quad's corners are red, green, blue and white, and so is its
    // texture: the bottom-left of the picture is near red times blue.
    let model = Model::load(&fixture("textured.obj")).unwrap();
    let camera = OrbitCamera::new()
        .framing(model.bounds().center(), model.bounds().radius())
        .looking(crate::camera::ViewDirection::Front);
    let rgba = render(&model, &camera, &RasterOptions::default());
    let top_right = pixel(&rgba, 256, 150, 106);
    let bottom_left = pixel(&rgba, 256, 106, 150);
    assert_ne!(top_right, bottom_left);
    assert_eq!(top_right[3], 255);
}

#[test]
fn an_alpha_mask_cuts_the_surface_away() {
    let mut model = Model::load(&fixture("cube.obj")).unwrap();
    let opaque = thumbnail(&model, &RasterOptions::default());
    let materials: Vec<ModelMaterial> = model
        .materials()
        .iter()
        .map(|m| {
            ModelMaterial::new(m.name(), [1.0, 1.0, 1.0, 0.1])
                .with_alpha_mode(super::super::AlphaMode::Mask(0.5))
        })
        .collect();
    model = Model::new(
        model.format(),
        model.parts().to_vec(),
        Vec::new(),
        materials,
        Vec::new(),
    );
    let cut = thumbnail(&model, &RasterOptions::default());
    assert_ne!(pixel(&opaque, 256, 128, 128)[3], 0);
    assert_eq!(pixel(&cut, 256, 128, 128)[3], 0);
}

#[test]
fn a_file_camera_sees_what_is_in_front_of_it() {
    let model = Model::load(&fixture("extensions.gltf")).unwrap();
    let options = RasterOptions {
        width: 32,
        height: 32,
        ..RasterOptions::default()
    };
    // The camera at z = 5 looks at the triangle and line on z = 0.
    let rgba = render_camera(&model, 0, &options, None).unwrap();
    let drawn = rgba.chunks_exact(4).filter(|p| p[3] > 0).count();
    assert!(drawn > 10, "{drawn}");
    assert!(render_camera(&model, 1, &options, None).is_none());
    // By the end the colour, the morph and the line's visibility moved.
    let later = render_camera(&model, 0, &options, Some((0, 1.0))).unwrap();
    assert_ne!(later, rgba);
}

#[test]
fn neutral_tone_mapping_rolls_off_bright_colours() {
    let dim = neutral(Vec3::splat(0.5));
    assert!((dim.x - 0.46).abs() < 1e-5, "{dim}");
    let bright = neutral(Vec3::new(20.0, 10.0, 1.0));
    assert!(
        bright.max_element() < 1.0 && bright.max_element() > 0.9,
        "{bright}"
    );
}
