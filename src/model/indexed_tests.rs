use super::*;

const QUAD: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
];

#[test]
fn indices_pick_triangles_with_face_normals() {
    let mesh = mesh("quad", &QUAD, None, None, &[0, 1, 2, 0, 2, 3]);
    assert_eq!(mesh.vertex_count(), 6);
    for v in mesh.vertices() {
        assert_eq!(v.normal, [0.0, 0.0, 1.0]);
    }
    assert_eq!(mesh.vertices()[4].pos, QUAD[2]);
}

#[test]
fn bad_indices_and_short_attributes_are_dropped() {
    let normals = [[0.0, 0.0, 2.0]; 3];
    let mesh = mesh("quad", &QUAD, Some(&normals), None, &[0, 1, 2, 0, 2, 9, 1]);
    assert_eq!(mesh.vertex_count(), 3);
    // Three normals for four positions do not belong to them.
    assert_eq!(mesh.vertices()[0].normal, [0.0, 0.0, 1.0]);
}

#[test]
fn file_normals_are_normalised_and_zero_ones_replaced() {
    let normals = [[0.0, 0.0, 2.0], [0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0; 3]];
    let uvs = [[0.5, 0.5]; 4];
    let mesh = mesh("quad", &QUAD, Some(&normals), Some(&uvs), &sequence(3));
    let v = mesh.vertices();
    assert_eq!(v[0].normal, [0.0, 0.0, 1.0]);
    assert_eq!(v[1].normal, [0.0, 0.0, 1.0]);
    assert_eq!(v[2].normal, [0.0, 1.0, 0.0]);
    assert_eq!(v[2].uv, [0.5, 0.5]);
}
