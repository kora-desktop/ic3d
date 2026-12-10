use super::super::tests::fixture;
use super::super::*;

#[test]
fn ascii_stl_gets_face_normals() {
    let model = Model::load(&fixture("tetra.stl")).unwrap();
    assert_eq!(model.stats().triangles, 4);
    for v in model.parts()[0].mesh().vertices() {
        assert!((Vec3::from(v.normal).length() - 1.0).abs() < 1e-5);
    }
}

#[test]
fn binary_stl_reads_too() {
    let mut bytes = vec![0_u8; 80];
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    for f in [
        0.0_f32, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ] {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes.extend_from_slice(&[0, 0]);
    let model = Model::from_bytes(&bytes, Format::Stl, None).unwrap();
    assert_eq!(model.stats().triangles, 1);
    assert_eq!(model.stats().vertices, 3);
}
