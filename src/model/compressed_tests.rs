use super::*;

#[test]
fn meshopt_views_decode_back_to_their_bytes() {
    let vertices: Vec<[u32; 3]> = (0..10).map(|i| [i, i * 2, i * 3]).collect();
    let encoded = meshopt::encode_vertex_buffer(&vertices).unwrap();
    let bytes = meshopt_decode(&encoded, 10, 12, "ATTRIBUTES", "NONE").unwrap();
    assert_eq!(bytes, to_bytes(&vertices.concat(), u32::to_ne_bytes));

    let indices: Vec<u32> = vec![0, 1, 2, 2, 1, 3];
    let encoded = meshopt::encode_index_buffer(&indices, 4).unwrap();
    let bytes = meshopt_decode(&encoded, 6, 4, "TRIANGLES", "NONE").unwrap();
    assert_eq!(bytes, to_bytes(&indices, u32::to_ne_bytes));
}

#[test]
fn broken_or_unknown_compressed_data_is_refused() {
    assert!(meshopt_decode(&[1, 2, 3], 10, 12, "ATTRIBUTES", "NONE").is_none());
    assert!(meshopt_decode(&[], 0, 12, "SOMETHING", "NONE").is_none());
    assert!(draco_decode(b"DRACO but not really").is_none());
}
