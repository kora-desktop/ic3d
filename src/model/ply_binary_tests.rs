use super::*;

fn file(format: &str, header: &str) -> Vec<u8> {
    format!("ply\nformat {format} 1.0\n{header}end_header\n").into_bytes()
}

const TRIANGLE: &str = "element vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\n";

fn triangle(big_endian: bool) -> Vec<u8> {
    let format = if big_endian {
        "binary_big_endian"
    } else {
        "binary_little_endian"
    };
    let mut bytes = file(format, TRIANGLE);
    for f in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0] {
        bytes.extend(if big_endian {
            f.to_be_bytes()
        } else {
            f.to_le_bytes()
        });
    }
    bytes.push(3);
    for i in [0_i32, 1, 2] {
        bytes.extend(if big_endian {
            i.to_be_bytes()
        } else {
            i.to_le_bytes()
        });
    }
    bytes
}

#[test]
fn reads_either_byte_order() {
    for big in [false, true] {
        let raw = read(&triangle(big)).unwrap();
        assert_eq!(
            raw.positions,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
        );
        assert_eq!(raw.indices, [0, 1, 2]);
        assert!(raw.normals.is_empty() && raw.colors.is_empty());
    }
}

#[test]
fn tells_binary_from_ascii() {
    assert!(is_binary(&triangle(false)));
    assert!(!is_binary(&file("ascii", TRIANGLE)));
}

#[test]
fn reads_normals_and_byte_colours() {
    let header = "element vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n";
    let mut bytes = file("binary_little_endian", header);
    for f in [1.0_f32, 2.0, 3.0, 0.0, 0.0, 1.0] {
        bytes.extend(f.to_le_bytes());
    }
    bytes.extend([255, 0, 51, 255]);
    let raw = read(&bytes).unwrap();
    assert_eq!(raw.normals, [[0.0, 0.0, 1.0]]);
    assert_eq!(raw.colors, [[1.0, 0.0, 0.2, 1.0]]);
}

#[test]
fn fans_polygons_and_skips_other_data() {
    // A face with a flag before its corners, then an element nobody reads.
    let header = "element vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty uchar flags\nproperty list uchar uint vertex_indices\nproperty list uchar float texcoord\nelement edge 1\nproperty int a\nproperty int b\n";
    let mut bytes = file("binary_little_endian", header);
    for f in [0.0_f32; 12] {
        bytes.extend(f.to_le_bytes());
    }
    bytes.push(7);
    bytes.push(4);
    for i in [0_u32, 1, 2, 3] {
        bytes.extend(i.to_le_bytes());
    }
    bytes.push(2);
    bytes.extend(0.5_f32.to_le_bytes());
    bytes.extend(0.5_f32.to_le_bytes());
    bytes.extend([0; 8]);
    let raw = read(&bytes).unwrap();
    assert_eq!(raw.indices, [0, 1, 2, 0, 2, 3]);
}

#[test]
fn negative_index_points_past_the_end() {
    let mut bytes = triangle(false);
    let at = bytes.len() - 4;
    bytes[at..].copy_from_slice(&(-1_i32).to_le_bytes());
    assert_eq!(read(&bytes).unwrap().indices[2], u32::MAX);
}

#[test]
fn short_body_is_an_error() {
    let bytes = triangle(false);
    assert!(read(&bytes[..bytes.len() - 2]).is_err());
}

#[test]
fn huge_claimed_count_fails_without_reserving_it() {
    let header =
        "element vertex 4000000000\nproperty float x\nproperty float y\nproperty float z\n";
    assert!(read(&file("binary_little_endian", header)).is_err());
}

#[test]
fn header_lines_may_end_in_crlf() {
    let mut bytes = b"ply\r\nformat binary_little_endian 1.0\r\nelement vertex 1\r\nproperty float x\r\nproperty float y\r\nproperty float z\r\nend_header\r\n".to_vec();
    for f in [4.0_f32, 5.0, 6.0] {
        bytes.extend(f.to_le_bytes());
    }
    assert_eq!(read(&bytes).unwrap().positions, [[4.0, 5.0, 6.0]]);
}
