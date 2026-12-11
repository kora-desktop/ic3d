use super::*;

fn red_green() -> ModelImage {
    ModelImage::new(2, 1, vec![255, 0, 0, 255, 0, 255, 0, 255]).unwrap()
}

#[test]
fn sampling_wraps_as_asked() {
    let image = red_green();
    // The centre of the left pixel, and one full width further on.
    assert_eq!(image.sample([0.25, 0.5], [Wrap::Repeat; 2])[0], 1.0);
    assert_eq!(image.sample([1.25, 0.5], [Wrap::Repeat; 2])[0], 1.0);
    // Clamped, everything past the right edge is green.
    assert_eq!(image.sample([3.0, 0.5], [Wrap::ClampToEdge; 2])[1], 1.0);
    // Mirrored, the next copy starts with green.
    assert_eq!(image.sample([1.25, 0.5], [Wrap::MirroredRepeat; 2])[1], 1.0);
}

#[test]
fn bytes_must_fill_the_picture() {
    assert!(ModelImage::new(2, 2, vec![0; 4]).is_none());
    assert!(ModelImage::decode(b"not a picture").is_none());
    let average = red_green().average();
    assert!((average[0] - 0.5).abs() < 1e-3 && (average[1] - 0.5).abs() < 1e-3);
}

#[test]
fn linear_samples_blend_after_decoding() {
    // Black and white side by side: halfway between them is half the light,
    // which is brighter than half the sRGB value decoded.
    let image = ModelImage::new(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).expect("an image");
    let wrap = [Wrap::ClampToEdge; 2];
    let linear = image.sample_linear([0.5, 0.5], wrap);
    assert!((linear[0] - 0.5).abs() < 1e-3, "{linear:?}");
    assert!((image.sample([0.5, 0.5], wrap)[0] - 0.5).abs() < 1e-3);
    assert_eq!(linear[3], 1.0);
}
