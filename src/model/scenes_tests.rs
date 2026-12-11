use super::*;
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/models/scenes.gltf")
}

#[test]
fn the_default_scene_is_read() {
    let model = Model::load(&fixture()).expect("the fixture loads");
    assert_eq!(model.scenes(), ["Small", "Scene 2"]);
    assert_eq!(model.scene(), Some(1));
    assert!(model.bounds().max().x > 6.0);
    assert!(model.unsupported().is_empty());
}

#[test]
fn another_scene_can_be_read() {
    let model = Model::load_scene(&fixture(), 0, &mut |_| {}).expect("the fixture loads");
    assert_eq!(model.scene(), Some(0));
    assert!(model.bounds().max().x < 2.0);
    // Past the last scene, the default.
    let model = Model::load_scene(&fixture(), 9, &mut |_| {}).expect("the fixture loads");
    assert_eq!(model.scene(), Some(1));
}

#[test]
fn other_formats_have_no_scenes() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/models/tetra.stl");
    let model = Model::load(&path).expect("the fixture loads");
    assert!(model.scenes().is_empty());
    assert_eq!(model.scene(), None);
}

#[test]
fn scattering_takes_the_light_transmission_would_pass() {
    let model = Model::load(&fixture()).expect("the fixture loads");
    let layers = model.materials()[0].layers();
    assert!((layers.scatter - 0.5).abs() < 1e-6);
    assert_eq!(layers.scatter_color, [1.0, 0.2, 0.1]);
    assert!(layers.transmission == 0.0);
}
