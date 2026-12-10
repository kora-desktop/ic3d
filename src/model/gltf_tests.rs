use super::super::tests::fixture;
use super::super::*;

#[test]
fn gltf_and_glb_read_the_same_scene() {
    let a = Model::load(&fixture("animated.gltf")).unwrap();
    let b = Model::load(&fixture("animated.glb")).unwrap();
    assert_eq!(a.stats(), b.stats());
    assert_eq!(a.format(), Format::Gltf);
    assert_eq!(b.format(), Format::Glb);
    let stats = a.stats();
    assert_eq!(
        (
            stats.vertices,
            stats.triangles,
            stats.materials,
            stats.animations
        ),
        (3, 1, 1, 1)
    );
    assert_eq!(a.materials()[0].name(), "orange");
    assert_eq!(a.materials()[0].base_color(), [1.0, 0.5, 0.0, 1.0]);
    assert_eq!(a.animations()[0].name(), "slide");
    assert_eq!(a.animations()[0].duration(), 1.0);
    assert_eq!(a.nodes().len(), 2);
    assert_eq!(a.nodes()[1].parent(), Some(0));
    assert_eq!(a.parts()[0].node(), Some(1));
}

#[test]
fn a_gltf_naming_an_outside_buffer_needs_its_folder() {
    let json = r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}]}"#;
    assert!(Model::from_bytes(json.as_bytes(), Format::Gltf, None).is_err());
}

#[test]
fn strips_and_fans_become_triangles() {
    assert_eq!(super::strip(&[0, 1, 2, 3]), vec![0, 1, 2, 2, 1, 3]);
    assert_eq!(super::fan(&[0, 1, 2, 3]), vec![0, 1, 2, 0, 2, 3]);
    assert!(super::strip(&[0, 1]).is_empty());
}
