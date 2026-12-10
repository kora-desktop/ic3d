use super::*;

fn locals(n: usize) -> Vec<(Vec3, Quat, Vec3)> {
    vec![(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE); n]
}

fn translation(interpolation: Interpolation, values: Vec<Vec4>) -> AnimationChannel {
    AnimationChannel::new(
        0,
        Target::Translation,
        interpolation,
        vec![0.0, 2.0],
        values,
    )
}

#[test]
fn linear_translation_is_halfway_at_the_middle() {
    let anim = Animation::new(
        "move",
        vec![translation(
            Interpolation::Linear,
            vec![Vec4::ZERO, Vec4::new(4.0, 0.0, 0.0, 0.0)],
        )],
    );
    assert_eq!(anim.duration(), 2.0);
    assert_eq!(anim.name(), "move");
    let mut l = locals(1);
    anim.apply(1.0, &mut l);
    assert!((l[0].0.x - 2.0).abs() < 1e-6);
    anim.apply(-1.0, &mut l);
    assert_eq!(l[0].0.x, 0.0);
    anim.apply(9.0, &mut l);
    assert_eq!(l[0].0.x, 4.0);
}

#[test]
fn step_holds_the_earlier_key() {
    let anim = Animation::new(
        "",
        vec![translation(
            Interpolation::Step,
            vec![Vec4::ZERO, Vec4::new(4.0, 0.0, 0.0, 0.0)],
        )],
    );
    let mut l = locals(1);
    anim.apply(1.9, &mut l);
    assert_eq!(l[0].0.x, 0.0);
}

#[test]
fn rotation_takes_the_short_arc() {
    let quarter = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let anim = Animation::new(
        "",
        vec![AnimationChannel::new(
            0,
            Target::Rotation,
            Interpolation::Linear,
            vec![0.0, 1.0],
            vec![Vec4::from(Quat::IDENTITY), Vec4::from(quarter)],
        )],
    );
    let mut l = locals(1);
    anim.apply(0.5, &mut l);
    let expected = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
    assert!(l[0].1.angle_between(expected) < 1e-4);
}

#[test]
fn cubic_spline_with_flat_tangents_eases() {
    let key = |x: f32| [Vec4::ZERO, Vec4::new(x, 0.0, 0.0, 0.0), Vec4::ZERO];
    let values = [key(0.0), key(4.0)].concat();
    let anim = Animation::new("", vec![translation(Interpolation::CubicSpline, values)]);
    let mut l = locals(1);
    anim.apply(1.0, &mut l);
    assert!((l[0].0.x - 2.0).abs() < 1e-5);
    anim.apply(0.5, &mut l);
    // Eased: slower than linear (1.0) near the start.
    assert!(l[0].0.x < 1.0 && l[0].0.x > 0.0);
}

#[test]
fn channels_for_missing_nodes_or_without_keys_do_nothing() {
    let anim = Animation::new(
        "",
        vec![
            AnimationChannel::new(
                5,
                Target::Scale,
                Interpolation::Linear,
                vec![0.0],
                vec![Vec4::ZERO],
            ),
            AnimationChannel::new(0, Target::Scale, Interpolation::Linear, vec![], vec![]),
        ],
    );
    let mut l = locals(1);
    anim.apply(0.0, &mut l);
    assert_eq!(l[0].2, Vec3::ONE);
    assert_eq!(anim.channels()[0].node(), 5);
}
