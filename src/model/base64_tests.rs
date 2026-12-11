use super::*;

#[test]
fn decodes_padded_and_unpadded_text() {
    assert_eq!(decode("aGVsbG8=").unwrap(), b"hello");
    assert_eq!(decode("aGVsbG8").unwrap(), b"hello");
    assert_eq!(decode("aGVs\nbG8=").unwrap(), b"hello");
    assert!(decode("a$b").is_none());
}
