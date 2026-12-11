use super::*;

fn point(layers: MaterialLayers) -> Point {
    Point {
        base: Vec3::splat(0.8),
        metallic: 0.0,
        roughness: 0.5,
        occlusion: 1.0,
        normal: Vec3::Z,
        view: Vec3::Z,
        tangent: Some(Vec3::X),
        layers,
        transmission: 1.0,
        clearcoat: 1.0,
        sheen: Vec3::ONE,
    }
}

#[test]
fn the_studio_is_brighter_above_than_below_and_blurs_with_roughness() {
    assert!(environment(Vec3::Y, 0.0).x > environment(Vec3::NEG_Y, 0.0).x);
    let key = Vec3::new(-0.45, 0.75, 0.5).normalize();
    // A sharp reflection of the key light is brighter than a blurred one.
    assert!(environment(key, 0.0).x > environment(key, 1.0).x);
}

#[test]
fn a_plain_surface_is_lit_and_opaque() {
    let lit = shade(
        &point(MaterialLayers::default()),
        1.0,
        &[(Vec3::Z, Vec3::ONE)],
    );
    assert!(lit.color.x > 0.2 && lit.color.x < 2.0, "{}", lit.color);
    assert_eq!(lit.through, Vec3::ZERO);
    let dark = shade(&point(MaterialLayers::default()), 0.0, &[]);
    assert_eq!(dark.color, Vec3::ZERO);
}

#[test]
fn glass_lets_tinted_light_through_and_a_coat_reflects() {
    let glass = MaterialLayers {
        transmission: 1.0,
        thickness: 1.0,
        attenuation_color: [1.0, 0.5, 0.5],
        attenuation_distance: 1.0,
        ..MaterialLayers::default()
    };
    let lit = shade(&point(glass), 1.0, &[]);
    assert!(
        lit.through.x > 0.5 && lit.through.y < lit.through.x,
        "{}",
        lit.through
    );

    let plain = shade(
        &point(MaterialLayers::default()),
        1.0,
        &[(Vec3::Z, Vec3::ONE)],
    );
    let coated = shade(
        &point(MaterialLayers {
            clearcoat: 1.0,
            ..MaterialLayers::default()
        }),
        1.0,
        &[(Vec3::Z, Vec3::ONE)],
    );
    assert_ne!(plain.color, coated.color);
}

#[test]
fn sheen_iridescence_and_anisotropy_change_the_colour() {
    let plain = shade(&point(MaterialLayers::default()), 1.0, &[]).color;
    for layers in [
        MaterialLayers {
            sheen_color: [1.0, 0.0, 0.0],
            sheen_roughness: 0.5,
            ..MaterialLayers::default()
        },
        MaterialLayers {
            iridescence: 1.0,
            ..MaterialLayers::default()
        },
        MaterialLayers {
            anisotropy: 0.9,
            ..MaterialLayers::default()
        },
    ] {
        let mut p = point(layers);
        p.view = Vec3::new(0.0, 0.6, 0.8);
        assert_ne!(shade(&p, 1.0, &[]).color, plain, "{layers:?}");
    }
}

#[test]
fn specular_glossiness_converts_to_metal_rough() {
    let (base, metallic) = from_specular_glossiness(Vec3::new(0.5, 0.2, 0.1), Vec3::splat(0.04));
    assert!(metallic < 0.05, "{metallic}");
    assert!((base.x - 0.5).abs() < 0.05, "{base}");
    let (gold, metal) = from_specular_glossiness(Vec3::ZERO, Vec3::new(1.0, 0.78, 0.34));
    assert!(metal > 0.9, "{metal}");
    assert!(gold.x > gold.z, "{gold}");
}

#[test]
fn scattering_glows_in_its_colour_when_lit_from_behind() {
    let red = MaterialLayers {
        scatter: 1.0,
        scatter_color: [1.0, 0.0, 0.0],
        ..MaterialLayers::default()
    };
    let behind = [(Vec3::NEG_Z, Vec3::ONE)];
    let plain = shade(&point(MaterialLayers::default()), 0.0, &behind);
    let lit = shade(&point(red), 0.0, &behind);
    assert_eq!(plain.color, Vec3::ZERO);
    assert!(lit.color.x > 0.1 && lit.color.y == 0.0, "{}", lit.color);
    assert_eq!(lit.through, Vec3::ZERO);
}
