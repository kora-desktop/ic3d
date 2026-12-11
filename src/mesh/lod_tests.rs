use super::*;

fn sphere() -> Mesh {
    // About 20,000 triangles: one chunk, several levels.
    Mesh::sphere(1.0, 100, 100)
}

#[test]
fn levels_halve_with_rising_error() {
    let lod = sphere().lod();
    assert_eq!(lod.chunk_count(), 1);
    let levels = &lod.chunks()[0].levels;
    assert!(levels.len() >= 4, "{} levels", levels.len());
    for pair in levels.windows(2) {
        assert!(pair[1].index_count < pair[0].index_count);
        assert!(pair[1].error >= pair[0].error);
        assert!(pair[1].vertex_count <= pair[0].vertex_count);
    }
    assert_eq!(levels[0].error, 0.0);
    assert!(lod.coarsest_triangle_count() < lod.triangle_count() / 8);
}

#[test]
fn the_full_level_keeps_every_triangle() {
    let mesh = sphere();
    let lod = mesh.lod();
    // The sphere's poles have degenerate triangles; they stay.
    assert_eq!(lod.triangle_count(), mesh.triangle_count());
}

#[test]
fn each_level_uses_a_prefix_of_the_vertices() {
    let lod = sphere().lod();
    let chunk = &lod.chunks()[0];
    for level in &chunk.levels {
        let start = level.first_index as usize;
        let indices = &chunk.indices[start..start + level.index_count as usize];
        assert!(indices.iter().all(|&i| i < level.vertex_count));
    }
}

#[test]
fn only_vertices_the_next_level_drops_morph() {
    let lod = sphere().lod();
    let chunk = &lod.chunks()[0];
    let last = chunk.levels.len() - 1;
    let mut morphing = 0;
    for (v, target) in chunk.targets.iter().enumerate() {
        if target[3] < 0.0 {
            continue;
        }
        morphing += 1;
        let level = target[3] as usize;
        assert!(level < last);
        // In its last level, and not in the next.
        assert!((v as u32) < chunk.levels[level].vertex_count);
        assert!((v as u32) >= chunk.levels[level + 1].vertex_count);
        // Its target is a vertex nearby on the sphere.
        let to = Vec3::from_slice(&target[..3]);
        assert!((to.length() - 1.0).abs() < 1e-3);
    }
    assert!(morphing > 0);
}

#[test]
fn unindexed_meshes_are_welded_first() {
    let mesh = sphere();
    let flat: Vec<Vertex> = mesh.triangles().flatten().collect();
    let unindexed = Mesh::custom(flat, "flat");
    assert!(unindexed.indices().is_none());
    let lod = unindexed.lod();
    assert!(lod.coarsest_triangle_count() < lod.triangle_count() / 8);
}

#[test]
fn colours_follow_their_vertices() {
    let mesh = Mesh::plane(2.0, 2.0);
    let colors: Vec<[f32; 4]> = mesh
        .vertices()
        .iter()
        .map(|v| {
            if v.pos[0] < 0.0 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 1.0, 1.0]
            }
        })
        .collect();
    let lod = mesh.with_colors(&colors).lod();
    let chunk = &lod.chunks()[0];
    let out = chunk.colors.as_ref().expect("colours kept");
    for (v, c) in chunk.vertices.iter().zip(out) {
        let red = v.pos[0] < 0.0;
        assert_eq!(c[0] == 255, red, "{v:?} {c:?}");
    }
}

#[test]
fn large_meshes_split_into_compact_chunks() {
    let mesh = Mesh::sphere(1.0, 400, 200);
    assert!(mesh.triangle_count() > LOD_CHUNK_TRIANGLES);
    let lod = mesh.lod();
    assert!(lod.chunk_count() >= 2);
    for chunk in lod.chunks() {
        assert!(chunk.levels[0].index_count as usize <= LOD_CHUNK_TRIANGLES * 3);
        // Spatially sorted: a chunk covers part of the sphere, not all of it.
        let size = chunk.max - chunk.min;
        assert!(size.x.min(size.y).min(size.z) < 2.0, "{size}");
    }
    assert_eq!(lod.triangle_count(), mesh.triangle_count());
}

#[test]
fn an_empty_mesh_has_no_chunks() {
    let lod = Mesh::custom(Vec::new(), "empty").lod();
    assert_eq!(lod.chunk_count(), 0);
    assert_eq!(lod.triangle_count(), 0);
}

#[test]
fn sample_keeps_a_spread_with_its_own_vertices() {
    let indices: Vec<u32> = (0..300).collect();
    let (sample, used) = super::sample(&indices, 300, 10);
    assert_eq!(sample.len(), 30);
    assert_eq!(used.len(), 30);
    assert_eq!(used[3], 30);
    assert!(sample.iter().all(|&i| (i as usize) < used.len()));
}

#[test]
fn preview_is_about_the_size_asked() {
    let mesh = sphere();
    let preview = mesh.preview(500);
    assert!(preview.triangle_count() > 0);
    assert!(
        preview.triangle_count() <= 1000,
        "{}",
        preview.triangle_count()
    );
}
