use super::*;
use std::path::PathBuf;

pub(super) fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/models")
        .join(name)
}

#[test]
fn load_reads_every_fixture_by_extension() {
    for name in [
        "animated.gltf",
        "animated.glb",
        "cube.obj",
        "tetra.stl",
        "tetra.ply",
    ] {
        let model = Model::load(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(model.stats().triangles > 0, "{name}");
        assert!(!model.bounds().is_empty(), "{name}");
    }
}

#[test]
fn load_reports_progress_to_the_end() {
    let mut seen = Vec::new();
    Model::load_with(&fixture("animated.glb"), &mut |p| seen.push(p)).unwrap();
    assert!(seen.windows(2).all(|w| w[0] <= w[1]), "{seen:?}");
    assert_eq!(seen.last(), Some(&1.0));
}

#[test]
fn unknown_missing_broken_and_empty_files_say_why() {
    assert_eq!(
        Model::load(Path::new("scene.fbx")).unwrap_err(),
        LoadError::UnknownFormat
    );
    assert!(matches!(
        Model::load(&fixture("missing.glb")).unwrap_err(),
        LoadError::Io(_)
    ));
    for format in Format::ALL {
        let err = Model::from_bytes(b"\x00\x01 not a model", format, None).unwrap_err();
        assert!(
            matches!(err, LoadError::Parse(_) | LoadError::Empty),
            "{format:?}: {err:?}"
        );
        assert!(!err.to_string().is_empty());
    }
    let empty = "solid x\nendsolid x\n";
    assert!(Model::from_bytes(empty.as_bytes(), Format::Stl, None).is_err());
}

#[test]
fn part_transforms_follow_the_node_tree_and_animation() {
    let model = Model::load(&fixture("animated.gltf")).unwrap();
    let rest = model.part_transforms(None);
    // The child is scaled by 2 under a root moved to z = -1.
    let p = rest[0].transform_point3(Vec3::new(1.0, 0.0, 0.0));
    assert!((p - Vec3::new(2.0, 0.0, -1.0)).length() < 1e-5, "{p}");
    let moved = model.part_transforms(Some((0, 0.5)));
    let p = moved[0].transform_point3(Vec3::ZERO);
    assert!((p - Vec3::new(1.0, 0.0, -1.0)).length() < 1e-5, "{p}");
    // An animation that does not exist leaves the rest pose.
    assert_eq!(model.part_transforms(Some((7, 0.5))), rest);
}

#[test]
fn stats_count_the_file() {
    let model = Model::load(&fixture("cube.obj")).unwrap();
    let stats = model.stats();
    assert_eq!(stats.triangles, 12);
    assert_eq!(stats.materials, 2);
    assert_eq!(stats.animations, 0);
    assert!((stats.size - Vec3::ONE).length() < 1e-6);
    assert!(stats.vertices >= 8);
}

#[test]
fn barycentric_uv_keeps_the_geometry() {
    let model = Model::load(&fixture("tetra.stl")).unwrap();
    let before = model.stats();
    let wire = model.with_barycentric_uv();
    assert_eq!(wire.stats(), before);
    assert_eq!(wire.parts()[0].mesh().vertices()[0].uv, [1.0, 0.0]);
}

#[test]
fn materials_map_to_instance_shininess() {
    let rough = ModelMaterial::new("", [1.0, 0.0, 0.0, 1.0]).with_finish(0.0, 1.0);
    let smooth = ModelMaterial::new("", [1.0, 0.0, 0.0, 1.0]).with_finish(2.0, -1.0);
    assert_eq!(rough.to_instance_material()[3], 2.0);
    assert_eq!(smooth.to_instance_material()[3], 256.0);
    assert_eq!(smooth.metallic(), 1.0);
    let model = Model::load(&fixture("tetra.stl")).unwrap();
    assert_eq!(
        model.material_of(&model.parts()[0]),
        ModelMaterial::default()
    );
}
