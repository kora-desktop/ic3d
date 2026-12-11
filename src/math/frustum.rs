//! Whether a box is out of sight, for skipping draws.

use glam::{Mat4, Vec3, Vec4};

/// Whether the box from `min` to `max`, carried into clip space by
/// `clip_from_local` (projection × view × model), lies wholly beyond one side
/// of the view. A box that only might be seen counts as seen, and so does an
/// empty one (`min` past `max`).
#[must_use]
pub fn box_outside_view(clip_from_local: Mat4, min: Vec3, max: Vec3) -> bool {
    if min.cmpgt(max).any() {
        return false;
    }
    // Left, right, bottom, top, near (either depth range), far.
    let mut outside = [true; 6];
    for i in 0..8 {
        let corner = Vec3::new(
            if i & 1 == 0 { min.x } else { max.x },
            if i & 2 == 0 { min.y } else { max.y },
            if i & 4 == 0 { min.z } else { max.z },
        );
        let c: Vec4 = clip_from_local * corner.extend(1.0);
        let sides = [
            c.x < -c.w,
            c.x > c.w,
            c.y < -c.w,
            c.y > c.w,
            c.z < -c.w,
            c.z > c.w,
        ];
        for (o, s) in outside.iter_mut().zip(sides) {
            *o &= s;
        }
    }
    outside.contains(&true)
}

#[cfg(test)]
#[path = "frustum_tests.rs"]
mod tests;
