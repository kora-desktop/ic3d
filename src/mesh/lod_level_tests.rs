use super::*;

fn levels(errors: &[f32]) -> Vec<LodLevel> {
    errors
        .iter()
        .map(|&error| LodLevel {
            first_index: 0,
            index_count: 3,
            vertex_count: 3,
            error,
        })
        .collect()
}

#[test]
fn close_up_draws_the_full_mesh() {
    let l = levels(&[0.0, 0.01, 0.02, 0.04]);
    assert_eq!(pick(&l, 1000.0, 1.0).0, 0);
}

#[test]
fn far_away_draws_the_coarsest_level() {
    let l = levels(&[0.0, 0.01, 0.02, 0.04]);
    assert_eq!(pick(&l, 1.0, 1.0), (3, 0.0));
}

#[test]
fn picks_the_coarsest_level_under_the_error() {
    let l = levels(&[0.0, 0.01, 0.02, 0.04]);
    // 0.02 * 60 = 1.2 px is too much, 0.01 * 60 = 0.6 px is fine.
    assert_eq!(pick(&l, 60.0, 1.0).0, 1);
}

#[test]
fn the_morph_is_complete_where_the_next_level_takes_over() {
    let l = levels(&[0.0, 0.01, 0.02, 0.04]);
    // Level 2 takes over at 50 px per unit.
    let (k, t) = pick(&l, 50.001, 1.0);
    assert_eq!(k, 1);
    assert!(t > 0.99, "{t}");
    let (k, t) = pick(&l, 49.999, 1.0);
    assert_eq!(k, 2);
    assert!(t < 0.01, "{t}");
}

#[test]
fn the_weight_rises_as_the_mesh_shrinks_on_screen() {
    let l = levels(&[0.0, 0.01, 0.02, 0.04]);
    let mut last = -1.0;
    for step in 0..50 {
        let pixels = 100.0 - step as f32;
        let (k, t) = pick(&l, pixels, 1.0);
        assert_eq!(k, 1);
        assert!(t >= last, "{pixels}: {t} after {last}");
        last = t;
    }
}

#[test]
fn a_single_level_never_morphs() {
    assert_eq!(pick(&levels(&[0.0]), 0.001, 1.0), (0, 0.0));
}
