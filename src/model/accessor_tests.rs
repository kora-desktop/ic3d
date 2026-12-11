use super::*;
use ::gltf::Gltf;

fn document(json: &str, bytes: &[u8]) -> (::gltf::Document, Vec<Data>) {
    let gltf = Gltf::from_slice_without_validation(json.as_bytes()).unwrap();
    (gltf.document, vec![Data(bytes.to_vec())])
}

const HEAD: &str = r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":16}],"#;

#[test]
fn normalized_shorts_become_minus_one_to_one() {
    let json = format!(
        r#"{HEAD}"bufferViews":[{{"buffer":0,"byteLength":8,"byteStride":4}}],"accessors":[{{"bufferView":0,"componentType":5122,"normalized":true,"count":2,"type":"VEC2"}}]}}"#
    );
    let bytes: Vec<u8> = [32767_i16, -32768, 0, 16384]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (doc, buffers) = document(&json, &bytes);
    let got = read::<2>(&doc.accessors().next().unwrap(), &buffers).unwrap();
    assert_eq!(got[0], [1.0, -1.0]);
    assert!((got[1][1] - 0.5).abs() < 1e-3);
    assert!(read::<3>(&doc.accessors().next().unwrap(), &buffers).is_none());
}

#[test]
fn sparse_values_replace_the_base_and_missing_views_are_zero() {
    let json = format!(
        r#"{HEAD}"bufferViews":[{{"buffer":0,"byteLength":4}},{{"buffer":0,"byteOffset":4,"byteLength":4}}],"accessors":[{{"componentType":5126,"count":3,"type":"SCALAR","sparse":{{"count":1,"indices":{{"bufferView":0,"componentType":5121}},"values":{{"bufferView":1}}}}}}]}}"#
    );
    let mut bytes = vec![2, 0, 0, 0];
    bytes.extend_from_slice(&7.0_f32.to_le_bytes());
    let (doc, buffers) = document(&json, &bytes);
    let got = read::<1>(&doc.accessors().next().unwrap(), &buffers).unwrap();
    assert_eq!(got, [[0.0], [0.0], [7.0]]);
}

#[test]
fn indices_past_the_buffer_are_refused() {
    let json = format!(
        r#"{HEAD}"bufferViews":[{{"buffer":0,"byteLength":4}}],"accessors":[{{"bufferView":0,"componentType":5125,"count":4,"type":"SCALAR"}}]}}"#
    );
    let (doc, buffers) = document(&json, &[1, 0, 0, 0]);
    assert!(read_indices(&doc.accessors().next().unwrap(), &buffers).is_none());
}
