use super::*;

#[test]
fn empty_box_has_no_size() {
    let b = Aabb::empty();
    assert!(b.is_empty());
    assert_eq!(b.size(), Vec3::ZERO);
    assert_eq!(b.center(), Vec3::ZERO);
    assert_eq!(b.radius(), 0.0);
    assert!(b.transformed(Mat4::IDENTITY).is_empty());
}

#[test]
fn include_grows_and_skips_non_finite_points() {
    let mut b = Aabb::empty();
    b.include(Vec3::new(1.0, 2.0, 3.0));
    b.include(Vec3::new(-1.0, 0.0, 5.0));
    b.include(Vec3::new(f32::NAN, 100.0, 0.0));
    assert_eq!(b.min(), Vec3::new(-1.0, 0.0, 3.0));
    assert_eq!(b.max(), Vec3::new(1.0, 2.0, 5.0));
    assert_eq!(b.center(), Vec3::new(0.0, 1.0, 4.0));
}

#[test]
fn union_and_transform() {
    let mut b = Aabb::new(Vec3::ZERO, Vec3::ONE);
    b.union(&Aabb::new(Vec3::splat(2.0), Vec3::splat(3.0)));
    b.union(&Aabb::empty());
    assert_eq!(b.size(), Vec3::splat(3.0));
    let moved = b.transformed(Mat4::from_translation(Vec3::X * 10.0));
    assert_eq!(moved.min(), Vec3::new(10.0, 0.0, 0.0));
    let turned = Aabb::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 1.0, 1.0))
        .transformed(Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2));
    assert!((turned.size() - Vec3::new(1.0, 2.0, 1.0)).length() < 1e-5);
    assert!((Aabb::new(Vec3::ZERO, Vec3::new(3.0, 4.0, 0.0)).radius() - 2.5).abs() < 1e-6);
}
