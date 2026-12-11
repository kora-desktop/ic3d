//! One simplified level of a mesh chunk, and picking which to draw.

/// Where a level's triangles sit in its chunk's index buffer, how many of
/// the chunk's vertices it uses (a prefix), and its error in the mesh's units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LodLevel {
    pub first_index: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub error: f32,
}

/// The level of `levels` (finest first, errors rising) to draw where one unit
/// covers `pixels` pixels: the coarsest whose error stays under `max_error`
/// pixels. With it, how far to morph toward the next level (0 to 1): the
/// morph ends where the next level takes over and starts where the level
/// itself took over, or at twice the switch distance, so it never jumps.
pub(crate) fn pick(levels: &[LodLevel], pixels: f32, max_error: f32) -> (usize, f32) {
    let mut k = 0;
    while k + 1 < levels.len() && levels[k + 1].error * pixels <= max_error {
        k += 1;
    }
    let Some(next) = levels.get(k + 1) else {
        return (k, 0.0);
    };
    // Pixels per unit at which the next level takes over, and at which this
    // one did.
    let low = max_error / next.error;
    let high = if levels[k].error > 0.0 {
        max_error / levels[k].error
    } else {
        f32::INFINITY
    };
    let top = high.min(2.0 * low);
    if top <= low {
        return (k, 0.0);
    }
    (k, ((top - pixels) / (top - low)).clamp(0.0, 1.0))
}

#[cfg(test)]
#[path = "lod_level_tests.rs"]
mod tests;
