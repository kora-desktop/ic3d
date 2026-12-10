use super::*;

#[test]
fn extensions_round_trip_in_any_case() {
    for format in Format::ALL {
        assert_eq!(Format::of_extension(format.extension()), Some(format));
        let upper = format.extension().to_ascii_uppercase();
        assert_eq!(Format::of_extension(&upper), Some(format));
        assert!(!format.name().is_empty());
        assert!(format.mime_type().contains('/'));
    }
    assert_eq!(Format::of_extension("blend"), None);
}

#[test]
fn paths_go_by_their_extension() {
    assert_eq!(
        Format::of_path(Path::new("/a/b/Helmet.GLB")),
        Some(Format::Glb)
    );
    assert_eq!(Format::of_path(Path::new("model")), None);
    assert_eq!(Format::of_path(Path::new("scene.fbx")), None);
}
