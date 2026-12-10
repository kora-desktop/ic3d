use super::*;
use glam::Vec4;

fn close(a: Vec3, b: Vec3) -> bool {
    (a - b).length() < 1e-4
}

#[test]
fn front_view_looks_down_negative_z() {
    let cam = OrbitCamera::new()
        .framing(Vec3::ZERO, 1.0)
        .looking(ViewDirection::Front);
    let eye = cam.eye();
    assert!(eye.z > 0.0 && eye.x.abs() < 1e-5 && eye.y.abs() < 1e-5);
}

#[test]
fn each_view_puts_the_eye_on_its_axis() {
    let cases = [
        (ViewDirection::Front, Vec3::Z),
        (ViewDirection::Back, -Vec3::Z),
        (ViewDirection::Left, -Vec3::X),
        (ViewDirection::Right, Vec3::X),
        (ViewDirection::Top, Vec3::Y),
        (ViewDirection::Bottom, -Vec3::Y),
    ];
    for (view, axis) in cases {
        let cam = OrbitCamera::new().looking(view);
        let dir = (cam.eye() - cam.target()).normalize();
        assert!(dir.dot(axis) > 0.999, "{view:?}: {dir}");
    }
}

#[test]
fn framing_fits_the_sphere_in_the_view() {
    let center = Vec3::new(3.0, -2.0, 1.0);
    let cam = OrbitCamera::new().framing(center, 2.0);
    assert!(close(cam.target(), center));
    let vp = cam.view_projection(1.0);
    // The sphere's extreme points along the camera's right and up axes land
    // inside clip space.
    let forward = (cam.target() - cam.eye()).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let up = right.cross(forward);
    for p in [
        center + right * 2.0,
        center - right * 2.0,
        center + up * 2.0,
        center - up * 2.0,
    ] {
        let clip = vp * Vec4::new(p.x, p.y, p.z, 1.0);
        let ndc = clip / clip.w;
        assert!(ndc.x.abs() < 1.0 && ndc.y.abs() < 1.0, "{p} -> {ndc}");
        assert!(ndc.z > 0.0 && ndc.z < 1.0);
    }
}

#[test]
fn framing_ignores_a_bad_radius() {
    let cam = OrbitCamera::new().framing(Vec3::ZERO, f32::NAN);
    assert!(cam.distance().is_finite() && cam.distance() > 0.0);
}

#[test]
fn orbit_keeps_distance_and_clamps_pitch() {
    let mut cam = OrbitCamera::new().framing(Vec3::ONE, 1.0);
    let d = cam.distance();
    cam.orbit(1.0, 10.0);
    assert!((cam.pitch() - PITCH_LIMIT).abs() < 1e-6);
    assert!(((cam.eye() - cam.target()).length() - d).abs() < 1e-4);
    cam.orbit(0.0, -20.0);
    assert!((cam.pitch() + PITCH_LIMIT).abs() < 1e-6);
}

#[test]
fn pan_moves_the_target_across_the_view() {
    let mut cam = OrbitCamera::new()
        .framing(Vec3::ZERO, 1.0)
        .looking(ViewDirection::Front);
    let before = cam.eye();
    cam.pan(100.0, 0.0, 500.0);
    // Dragging right moves the scene right, so the target moves left (-X).
    assert!(cam.target().x < 0.0);
    assert!(cam.target().y.abs() < 1e-5 && cam.target().z.abs() < 1e-5);
    assert!(((cam.eye() - before) - cam.target()).length() < 1e-4);
    cam.pan(0.0, 100.0, 500.0);
    assert!(cam.target().y > 0.0);
}

#[test]
fn zoom_is_bounded_by_the_framed_radius() {
    let mut cam = OrbitCamera::new().framing(Vec3::ZERO, 1.0);
    cam.zoom(0.5);
    let half = cam.distance();
    cam.zoom(0.0);
    cam.zoom(f32::NAN);
    assert_eq!(cam.distance(), half);
    for _ in 0..100 {
        cam.zoom(0.5);
    }
    assert!((cam.distance() - 0.02).abs() < 1e-6);
    for _ in 0..100 {
        cam.zoom(2.0);
    }
    assert!((cam.distance() - 200.0).abs() < 1e-3);
}

#[test]
fn clip_planes_hold_the_framed_sphere() {
    let cam = OrbitCamera::new().framing(Vec3::ZERO, 10.0);
    let (near, far) = cam.clip();
    assert!(near > 0.0 && near < cam.distance() - 10.0);
    assert!(far > cam.distance() + 10.0);
    let pc = cam.camera(2.0);
    assert!(close(pc.camera_position(), cam.eye()));
}
