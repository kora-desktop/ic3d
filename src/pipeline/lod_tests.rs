use super::*;

fn view() -> LodView {
    let projection = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 100.0);
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
    LodView::new(projection * view, Vec3::new(0.0, 0.0, 10.0), 1000.0)
}

#[test]
fn a_unit_at_distance_one_covers_half_the_viewport_at_ninety_degrees() {
    // tan(45°) = 1: one unit at distance 1 spans half the height.
    let v = view();
    let ppu = v.pixels_per_unit(Vec3::ZERO, 1.0);
    assert!((ppu - 500.0 / 9.0).abs() < 1e-2, "{ppu}");
}

#[test]
fn farther_spheres_cover_fewer_pixels() {
    let v = view();
    assert!(
        v.pixels_per_unit(Vec3::new(0.0, 0.0, -20.0), 1.0) < v.pixels_per_unit(Vec3::ZERO, 1.0)
    );
}

#[test]
fn the_eye_inside_a_sphere_draws_it_at_full_detail() {
    let v = view();
    assert!(v.pixels_per_unit(Vec3::new(0.0, 0.0, 10.0), 1.0) > 1e5);
}

#[test]
fn orthographic_views_ignore_distance() {
    let projection = Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.1, 100.0);
    let v = LodView::new(projection, Vec3::ZERO, 200.0);
    let near = v.pixels_per_unit(Vec3::new(0.0, 0.0, -1.0), 0.1);
    let far = v.pixels_per_unit(Vec3::new(0.0, 0.0, -50.0), 0.1);
    assert!((near - 100.0).abs() < 1e-3);
    assert!((near - far).abs() < 1e-6);
}

#[test]
fn no_level_binds_the_first_entry() {
    assert_eq!(params_range(None), 0..16);
}

#[test]
fn levels_and_weights_bind_their_own_entries() {
    assert_eq!(params_range(Some((0, 0.0))), 16..32);
    assert_eq!(params_range(Some((0, 1.0))).start, 16 * (1 + 64));
    assert_eq!(params_range(Some((1, 0.0))).start, 16 * (1 + 65));
    // Out-of-range levels and weights are clamped into the table.
    let last = params_range(Some((99, 7.0)));
    assert_eq!(last.end, 16 * (1 + MAX_LEVELS as u64 * 65));
}
