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
