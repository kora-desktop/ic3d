use super::*;
use crate::mesh::Mesh;

fn lod() -> LodMesh {
    Mesh::sphere(1.0, 120, 120).lod()
}

#[test]
fn bytes_grow_with_finer_levels() {
    let lod = lod();
    let chunk = &lod.chunks()[0];
    let last = chunk.levels.len() - 1;
    assert!(resident_bytes(chunk, 0) > resident_bytes(chunk, last) * 4);
    for k in 0..last {
        assert!(resident_bytes(chunk, k) > resident_bytes(chunk, k + 1));
    }
}

#[test]
fn the_default_budget_fits_a_laptop() {
    let budget = StreamBudget::default();
    assert_eq!(budget.resident_bytes(), 768 << 20);
}
