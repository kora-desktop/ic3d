//! Turning indexed triangles into the flat vertex list a [`Mesh`] draws.

use crate::mesh::Mesh;
use crate::pipeline::gpu_types::Vertex;
use glam::Vec3;

/// The triangles `indices` picks from `positions`, with the file's normals and
/// UVs when it has them. A triangle without normals gets its face's normal. An
/// index past the end drops its triangle.
pub(crate) fn mesh(
    label: &str,
    positions: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    uvs: Option<&[[f32; 2]]>,
    indices: &[u32],
) -> Mesh {
    let normals = normals.filter(|n| n.len() == positions.len());
    let uvs = uvs.filter(|u| u.len() == positions.len());
    let mut vertices = Vec::with_capacity(indices.len() - indices.len() % 3);
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let face = face_normal(positions[a], positions[b], positions[c]);
        for i in [a, b, c] {
            let normal = normals.map_or(face, |n| usable(n[i]).unwrap_or(face));
            vertices.push(Vertex {
                pos: positions[i],
                normal,
                uv: uvs.map_or([0.0, 0.0], |u| u[i]),
            });
        }
    }
    Mesh::custom(vertices, label)
}

/// Per-vertex `values` in the order [`mesh`] draws `indices`, skipping the
/// triangles it skips.
pub(crate) fn flatten<T: Copy>(values: &[T], indices: &[u32], count: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(indices.len() - indices.len() % 3);
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if a >= count
            || b >= count
            || c >= count
            || a >= values.len()
            || b >= values.len()
            || c >= values.len()
        {
            continue;
        }
        out.extend([values[a], values[b], values[c]]);
    }
    out
}

/// Triangles drawn per point by [`points`].
const POINT_VERTICES: usize = 12;

/// A point cloud as a small tetrahedron at each listed point, sized from how
/// densely the points fill their box, so it shows like any other surface.
pub(crate) fn points(label: &str, positions: &[[f32; 3]], listed: &[u32]) -> Mesh {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for p in positions {
        min = min.min(Vec3::from(*p));
        max = max.max(Vec3::from(*p));
    }
    let diagonal = (max - min).length();
    #[allow(clippy::cast_precision_loss)]
    let r = (diagonal / (2.0 * (listed.len().max(1) as f32).sqrt()))
        .clamp(diagonal * 0.000_5, diagonal * 0.01)
        .max(1e-6);
    let corners = [
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(-1.0, -1.0, 1.0),
    ];
    let faces = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    let mut vertices = Vec::with_capacity(listed.len() * POINT_VERTICES);
    for &i in listed {
        let Some(p) = positions.get(i as usize) else {
            continue;
        };
        let centre = Vec3::from(*p);
        for face in faces {
            let normal = (corners[face[0]] + corners[face[1]] + corners[face[2]]).normalize();
            for k in face {
                vertices.push(Vertex {
                    pos: (centre + corners[k] * r).to_array(),
                    normal: normal.to_array(),
                    uv: [0.0, 0.0],
                });
            }
        }
    }
    Mesh::custom(vertices, label)
}

/// Per-point `values` repeated for each vertex [`points`] draws.
pub(crate) fn spread_points<T: Copy>(
    values: &[T],
    listed: &[u32],
    positions: &[[f32; 3]],
) -> Vec<T> {
    let mut out = Vec::with_capacity(listed.len() * POINT_VERTICES);
    for &i in listed {
        let i = i as usize;
        if i >= positions.len() {
            continue;
        }
        if let Some(v) = values.get(i) {
            out.extend(std::iter::repeat_n(*v, POINT_VERTICES));
        }
    }
    out
}

/// Vertices [`lines`] draws per segment.
const LINE_VERTICES: usize = 18;

/// Each `[a, b]` segment between `positions` as a thin three-sided tube, so
/// lines show in a triangle renderer. Segments with an index past the end are
/// dropped.
pub(crate) fn lines(label: &str, positions: &[[f32; 3]], segments: &[[u32; 2]]) -> Mesh {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for p in positions {
        min = min.min(Vec3::from(*p));
        max = max.max(Vec3::from(*p));
    }
    let r = ((max - min).length() * 0.002).max(1e-6);
    let mut vertices = Vec::with_capacity(segments.len() * LINE_VERTICES);
    for &[a, b] in segments {
        let (Some(a), Some(b)) = (positions.get(a as usize), positions.get(b as usize)) else {
            continue;
        };
        let (a, b) = (Vec3::from(*a), Vec3::from(*b));
        let axis = (b - a).normalize_or(Vec3::X);
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        let around = |k: usize| {
            #[allow(clippy::cast_precision_loss)]
            let angle = k as f32 * std::f32::consts::TAU / 3.0;
            u * angle.cos() + v * angle.sin()
        };
        for k in 0..3 {
            let (e0, e1) = (around(k), around(k + 1));
            let normal = (e0 + e1).normalize().to_array();
            for p in [
                a + e0 * r,
                b + e0 * r,
                b + e1 * r,
                a + e0 * r,
                b + e1 * r,
                a + e1 * r,
            ] {
                vertices.push(Vertex {
                    pos: p.to_array(),
                    normal,
                    uv: [0.0, 0.0],
                });
            }
        }
    }
    Mesh::custom(vertices, label)
}

/// Per-vertex `values` laid out as [`lines`] draws them: each end of a
/// segment keeps its own value.
pub(crate) fn spread_lines<T: Copy>(values: &[T], segments: &[[u32; 2]]) -> Vec<T> {
    let mut out = Vec::with_capacity(segments.len() * LINE_VERTICES);
    for &[a, b] in segments {
        let (Some(&a), Some(&b)) = (values.get(a as usize), values.get(b as usize)) else {
            continue;
        };
        for _ in 0..3 {
            out.extend([a, b, b, a, b, a]);
        }
    }
    out
}

/// `0, 1, 2, ...` for a list of positions that are already triangles.
pub(crate) fn sequence(count: usize) -> Vec<u32> {
    (0..count as u32).collect()
}

fn usable(n: [f32; 3]) -> Option<[f32; 3]> {
    let v = Vec3::from(n);
    let len = v.length();
    (len.is_finite() && len > 1e-8).then(|| (v / len).to_array())
}

fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let (a, b, c) = (Vec3::from(a), Vec3::from(b), Vec3::from(c));
    let n = (b - a).cross(c - a);
    if n.length_squared() < 1e-24 {
        return [0.0, 0.0, 1.0];
    }
    n.normalize().to_array()
}

#[cfg(test)]
#[path = "indexed_tests.rs"]
mod tests;
