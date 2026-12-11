use super::*;

#[test]
fn point_light_falls_off_with_distance_and_range() {
    let light = ModelLight::new("p", LightKind::Point).with_color([1.0, 0.5, 0.0], 4.0);
    assert_eq!(light.intensity(), 4.0);
    assert!((light.falloff(2.0, 1.0) - 0.25).abs() < 1e-6);
    let limited = light.with_range(Some(2.0));
    assert_eq!(limited.falloff(2.0, 1.0), 0.0);
    assert!(limited.falloff(1.0, 1.0) > 0.9);
}

#[test]
fn spot_light_is_dark_outside_its_cone() {
    let spot = ModelLight::new(
        "s",
        LightKind::Spot {
            inner: 0.2,
            outer: 0.4,
        },
    );
    assert!((spot.falloff(1.0, 1.0) - 1.0).abs() < 1e-6);
    assert_eq!(spot.falloff(1.0, 0.5_f32.cos()), 0.0);
    let directional = ModelLight::new("d", LightKind::Directional);
    assert_eq!(directional.falloff(100.0, 0.0), 1.0);
}

#[test]
fn animated_values_replace_the_file_values() {
    let mut spot = ModelLight::new(
        "s",
        LightKind::Spot {
            inner: 0.2,
            outer: 0.4,
        },
    );
    spot.animate(LightProperty::Color, &[0.0, 1.0, 0.0]);
    spot.animate(LightProperty::Intensity, &[3.0]);
    spot.animate(LightProperty::OuterCone, &[0.6]);
    spot.animate(LightProperty::Range, &[5.0]);
    assert_eq!(spot.color(), [0.0, 1.0, 0.0]);
    assert_eq!(spot.intensity(), 3.0);
    assert_eq!(spot.range(), Some(5.0));
    assert_eq!(
        spot.kind(),
        LightKind::Spot {
            inner: 0.2,
            outer: 0.6
        }
    );
}
