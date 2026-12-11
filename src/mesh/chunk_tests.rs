use super::*;

fn vertex(x: f32, y: f32, z: f32) -> Vertex {
    Vertex {
        pos: [x, y, z],
        normal: [0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
    }
}

/// A strip of `n` triangles along x sharing their edges: `n + 2` vertices.
fn strip(n: usize) -> (Vec<Vertex>, Vec<u32>) {
    let vertices = (0..n + 2)
        .map(|i| vertex(i as f32, (i % 2) as f32, 0.0))
        .collect();
    let indices = (0..n as u32).flat_map(|t| [t, t + 1, t + 2]).collect();
    (vertices, indices)
}

/// A piece as owned parts: vertices, indices, min, max.
type Owned = (Vec<Vertex>, Option<Vec<u32>>, Vec3, Vec3);

fn pieces(mesh: &Mesh, per_chunk: usize) -> Vec<Owned> {
    let mut out = Vec::new();
    split(mesh, per_chunk, |p| {
        out.push((p.vertices.into_owned(), p.indices, p.min, p.max));
        assert!(p.colors.is_none());
    });
    out
}

#[test]
fn per_chunk_fits_the_buffer_limit() {
    let per_triangle = 3 * std::mem::size_of::<Vertex>() as u64;
    assert_eq!(triangles_per_chunk(u64::MAX), CHUNK_TRIANGLES);
    assert_eq!(triangles_per_chunk(per_triangle * 10), 10);
    assert_eq!(triangles_per_chunk(1), 1);
}

#[test]
fn unindexed_mesh_splits_in_draw_order() {
    let (vertices, indices) = strip(5);
    let flat: Vec<Vertex> = indices.iter().map(|&i| vertices[i as usize]).collect();
    let mesh = Mesh::custom(flat.clone(), "flat");
    let got = pieces(&mesh, 2);
    assert_eq!(got.len(), 3);
    assert_eq!(got.iter().map(|p| p.0.len()).collect::<Vec<_>>(), [6, 6, 3]);
    assert!(got.iter().all(|p| p.1.is_none()));
    let joined: Vec<Vertex> = got.into_iter().flat_map(|p| p.0).collect();
    assert_eq!(joined, flat);
}

#[test]
fn indexed_pieces_draw_the_same_triangles() {
    let (vertices, indices) = strip(7);
    let mesh = Mesh::indexed(vertices, indices, "strip");
    let want: Vec<[Vertex; 3]> = mesh.triangles().collect();
    let got = pieces(&mesh, 3);
    assert_eq!(got.len(), 3);
    let mut drawn = Vec::new();
    for (vertices, indices, _, _) in &got {
        let indices = indices.as_ref().expect("indexed piece");
        // A piece keeps only the vertices its triangles use.
        assert!(vertices.len() <= indices.len());
        for tri in indices.chunks_exact(3) {
            drawn.push([tri[0], tri[1], tri[2]].map(|i| vertices[i as usize]));
        }
    }
    assert_eq!(drawn, want);
}

#[test]
fn pieces_carry_their_bounds() {
    let (vertices, indices) = strip(4);
    let mesh = Mesh::indexed(vertices, indices, "strip");
    let got = pieces(&mesh, 2);
    assert_eq!(got[0].2, Vec3::new(0.0, 0.0, 0.0));
    assert_eq!(got[0].3, Vec3::new(3.0, 1.0, 0.0));
    assert_eq!(got[1].2, Vec3::new(2.0, 0.0, 0.0));
    assert_eq!(got[1].3, Vec3::new(5.0, 1.0, 0.0));
}

#[test]
fn empty_mesh_gives_one_empty_piece() {
    let got = pieces(&Mesh::custom(Vec::new(), "empty"), 4);
    assert_eq!(got.len(), 1);
    assert!(got[0].0.is_empty());
    let got = pieces(&Mesh::indexed(Vec::new(), Vec::new(), "empty"), 4);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].1.as_deref(), Some(&[][..]));
}

#[test]
fn colours_follow_their_vertices() {
    let (vertices, indices) = strip(5);
    let colors: Vec<[f32; 4]> = (0..vertices.len())
        .map(|i| [i as f32 / 10.0, 0.0, 0.0, 1.0])
        .collect();
    let mesh = Mesh::indexed(vertices, indices, "strip").with_colors(&colors);
    let stored = mesh.colors().unwrap().to_vec();
    let mut seen = Vec::new();
    split(&mesh, 2, |p| {
        let piece_colors = p.colors.expect("coloured piece");
        assert_eq!(piece_colors.len(), p.vertices.len());
        for (v, c) in p.vertices.iter().zip(piece_colors.iter()) {
            let i = v.pos[0] as usize;
            seen.push((stored[i], *c));
        }
    });
    assert!(seen.iter().all(|(want, got)| want == got));

    let flat = mesh.with_barycentric_uv();
    let mut count = 0;
    split(&flat, 2, |p| count += p.colors.map_or(0, |c| c.len()));
    assert_eq!(count, flat.vertices().len());
}
