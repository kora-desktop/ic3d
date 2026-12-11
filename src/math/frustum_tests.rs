use super::*;

fn view() -> Mat4 {
    let projection = Mat4::perspective_rh(1.0, 1.0, 0.1, 100.0);
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
    projection * view
}

#[test]
fn box_in_front_is_seen() {
    assert!(!box_outside_view(
        view(),
        Vec3::splat(-1.0),
        Vec3::splat(1.0)
    ));
}

#[test]
fn box_to_the_side_is_outside() {
    let m = view() * Mat4::from_translation(Vec3::new(50.0, 0.0, 0.0));
    assert!(box_outside_view(m, Vec3::splat(-1.0), Vec3::splat(1.0)));
}

#[test]
fn box_behind_the_eye_is_outside() {
    let m = view() * Mat4::from_translation(Vec3::new(0.0, 0.0, 30.0));
    assert!(box_outside_view(m, Vec3::splat(-1.0), Vec3::splat(1.0)));
}

#[test]
fn box_past_the_far_plane_is_outside() {
    let m = view() * Mat4::from_translation(Vec3::new(0.0, 0.0, -500.0));
    assert!(box_outside_view(m, Vec3::splat(-1.0), Vec3::splat(1.0)));
}

#[test]
fn box_across_an_edge_is_seen() {
    // Straddles the right edge of the view.
    let m = view() * Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0));
    assert!(!box_outside_view(m, Vec3::splat(-2.0), Vec3::splat(2.0)));
}

#[test]
fn box_around_the_eye_is_seen() {
    assert!(!box_outside_view(
        view(),
        Vec3::splat(-20.0),
        Vec3::splat(20.0)
    ));
}

#[test]
fn empty_box_is_seen() {
    assert!(!box_outside_view(view(), Vec3::ONE, Vec3::ZERO));
}
