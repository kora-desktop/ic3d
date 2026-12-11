use super::*;

#[test]
fn morph_targets_add_their_weighted_offsets() {
    let morph = PartMorph::new(vec![vec![[0.0, 0.0, 2.0]], Vec::new()]).with_weights(&[0.5, 1.0]);
    assert_eq!(morph.weights(), [0.5, 1.0]);
    assert_eq!(
        morph.apply(0, [1.0, 0.0, 0.0], morph.weights()),
        [1.0, 0.0, 1.0]
    );
}

#[test]
fn skins_answer_per_vertex() {
    let skin = PartSkin::new(vec![[1, 0, 0, 0]], vec![[1.0, 0.0, 0.0, 0.0]]);
    assert_eq!(
        skin.influence(0),
        Some(([1, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]))
    );
    assert_eq!(skin.influence(1), None);
    let joints = ModelSkin::new(vec![3], Vec::new());
    assert_eq!(joints.joints(), [3]);
    assert_eq!(joints.inverse_bind(0), Mat4::IDENTITY);
}
