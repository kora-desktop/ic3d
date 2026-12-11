use super::*;

#[test]
fn done_when_nothing_is_building_or_pending() {
    assert!(Refining::default().is_done());
    assert!((Refining::default().progress() - 1.0).abs() < f32::EPSILON);
    assert!(!Refining::new(1, 0, 0).is_done());
    assert!(!Refining::new(0, 3, 10).is_done());
}

#[test]
fn progress_counts_chunks_at_the_wanted_detail() {
    assert!(Refining::new(1, 0, 0).progress().abs() < f32::EPSILON);
    assert!((Refining::new(0, 3, 12).progress() - 0.75).abs() < 1e-6);
    assert!(Refining::new(0, 5, 0).progress().abs() < f32::EPSILON);
}

#[test]
fn only_large_meshes_refine() {
    assert!(!refines(&Mesh::cube(1.0)));
}
