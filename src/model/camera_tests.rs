use super::*;
use glam::Vec3;

#[test]
fn perspective_camera_maps_its_near_and_far_planes_to_depth_0_and_1() {
    let camera = ModelCamera::new(
        "c",
        Projection::Perspective {
            yfov: 1.0,
            aspect: None,
            znear: 0.5,
            zfar: Some(10.0),
        },
        3,
    );
    assert_eq!(camera.node(), 3);
    assert_eq!(camera.name(), "c");
    let m = camera.projection_matrix(1.5);
    let near = m.project_point3(Vec3::new(0.0, 0.0, -0.5));
    let far = m.project_point3(Vec3::new(0.0, 0.0, -10.0));
    assert!(near.z.abs() < 1e-5);
    assert!((far.z - 1.0).abs() < 1e-4);
}

#[test]
fn infinite_and_orthographic_cameras_project() {
    let infinite = ModelCamera::new(
        "",
        Projection::Perspective {
            yfov: 1.0,
            aspect: Some(1.0),
            znear: 0.1,
            zfar: None,
        },
        0,
    );
    let p = infinite
        .projection_matrix(1.0)
        .project_point3(Vec3::new(0.0, 0.0, -1000.0));
    assert!(p.z > 0.0 && p.z < 1.0);
    let ortho = ModelCamera::new(
        "",
        Projection::Orthographic {
            xmag: 2.0,
            ymag: 1.0,
            znear: 0.0,
            zfar: 10.0,
        },
        0,
    );
    let edge = ortho
        .projection_matrix(2.0)
        .project_point3(Vec3::new(2.0, 1.0, -5.0));
    assert!((edge.x - 1.0).abs() < 1e-5 && (edge.y - 1.0).abs() < 1e-5);
}
