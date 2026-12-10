use super::super::tests::fixture;
use super::super::*;

#[test]
fn ply_fans_polygons_and_averages_vertex_colours() {
    let model = Model::load(&fixture("tetra.ply")).unwrap();
    let stats = model.stats();
    assert_eq!(
        (stats.vertices, stats.triangles, stats.materials),
        (4, 3, 1)
    );
    let [r, g, b, _] = model.materials()[0].base_color();
    assert!(r > 0.99 && g < 0.01 && b < 0.01);
}

#[test]
fn binary_ply_reads_too() {
    let mut bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar uint vertex_indices\nend_header\n".to_vec();
    for f in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes.push(3);
    for i in [0_u32, 1, 2] {
        bytes.extend_from_slice(&i.to_le_bytes());
    }
    let model = Model::from_bytes(&bytes, Format::Ply, None).unwrap();
    assert_eq!(model.stats().triangles, 1);
    assert!(model.materials().is_empty());
}

#[test]
fn ply_without_faces_is_empty() {
    let bytes = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n";
    assert_eq!(
        Model::from_bytes(bytes, Format::Ply, None).unwrap_err(),
        LoadError::Empty
    );
}
