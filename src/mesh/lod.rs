//! Levels of detail: a mesh cut into compact chunks, each simplified again
//! and again with its border locked, so neighbouring chunks drawn at
//! different levels still meet without cracks.

use super::chunk::{GpuChunk, GpuLod};
use super::lod_level::LodLevel;
use super::{Mesh, MeshBuffer};
use crate::pipeline::gpu_types::Vertex;
use crate::pipeline::lod::MAX_LEVELS;
use bytemuck::Zeroable;
use glam::Vec3;
use iced::wgpu;
use meshopt::{SimplifyOptions, VertexDataAdapter, VertexStream};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Triangles per chunk before simplification: few enough that a chunk's
/// level follows its own distance, enough to keep draws few.
pub(crate) const LOD_CHUNK_TRIANGLES: usize = 1 << 16;

/// A level stops being halved once it has this few triangles.
const MIN_TRIANGLES: usize = 256;

/// A simplification that keeps more than this share of its input has hit
/// the locked border, and ends the chain.
const MIN_REDUCTION: f32 = 0.85;

/// A mesh with levels of detail, from [`Mesh::lod`]: upload it in place of
/// the mesh and draw it with
/// [`RenderPipeline3D::draw_lod`](crate::RenderPipeline3D::draw_lod).
/// A clone is cheap.
#[derive(Debug, Clone)]
pub struct LodMesh {
    chunks: Arc<[LodChunk]>,
    pub(crate) label: String,
    fingerprint: u64,
    vertex_count: u32,
}

/// One chunk: its vertices ordered so each level uses a prefix, its levels'
/// triangles coarsest first in one index list, and its morph targets.
#[derive(Debug)]
pub(crate) struct LodChunk {
    pub vertices: Vec<Vertex>,
    pub colors: Option<Vec<[u8; 4]>>,
    pub targets: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    /// Finest first.
    pub levels: Vec<LodLevel>,
    pub min: Vec3,
    pub max: Vec3,
}

impl LodMesh {
    /// Build the levels of `mesh` on every core. Takes about a second per
    /// ten million triangles; run it off the UI thread.
    #[must_use]
    pub fn build(mesh: &Mesh) -> Self {
        let (vertices, colors, indices) = welded(mesh);
        let sorted = if indices.is_empty() {
            Vec::new()
        } else {
            meshopt::spatial_sort_triangles(&indices, &positions(&vertices))
        };
        drop(indices);
        let parts: Vec<&[u32]> = sorted.chunks(LOD_CHUNK_TRIANGLES * 3).collect();
        let chunks = parallel(&parts, |part| chunk(&vertices, colors.as_deref(), part));
        Self {
            chunks: chunks.into(),
            label: mesh.label().to_owned(),
            fingerprint: mesh.fingerprint(),
            vertex_count: mesh.vertex_count(),
        }
    }

    /// How many chunks the mesh was cut into.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Triangles at the full level, summed over chunks.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.level_triangles(0)
    }

    /// Triangles when every chunk is drawn at its coarsest level.
    #[must_use]
    pub fn coarsest_triangle_count(&self) -> usize {
        self.level_triangles(usize::MAX)
    }

    fn level_triangles(&self, level: usize) -> usize {
        self.chunks()
            .iter()
            .filter_map(|c| c.levels.get(level).or(c.levels.last()))
            .map(|l| l.index_count as usize / 3)
            .sum()
    }

    /// The [`Mesh::fingerprint`] of the mesh the levels were built from, so
    /// swapping the levels in for the mesh does not count as a new mesh.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub(crate) fn chunks(&self) -> &[LodChunk] {
        &self.chunks
    }

    /// Upload every chunk with all its levels.
    #[must_use]
    pub fn upload(&self, device: &wgpu::Device) -> MeshBuffer {
        if self.chunks.is_empty() {
            let mut empty = Mesh::custom(Vec::new(), self.label.clone()).upload(device);
            empty.fingerprint = self.fingerprint;
            return empty;
        }
        self.upload_from(device, |_| 0)
    }

    /// Upload each chunk's levels from `resident(chunk)` to the coarsest.
    pub(crate) fn upload_from(
        &self,
        device: &wgpu::Device,
        resident: impl Fn(&LodChunk) -> usize,
    ) -> MeshBuffer {
        if self.chunks.is_empty() {
            let mut empty = Mesh::custom(Vec::new(), self.label.clone()).upload(device);
            empty.fingerprint = self.fingerprint;
            return empty;
        }
        let chunks = self
            .chunks
            .iter()
            .map(|c| upload_prefix(device, &self.label, c, resident(c)))
            .collect();
        MeshBuffer {
            chunks,
            vertex_count: self.vertex_count,
            fingerprint: self.fingerprint,
            source: None,
        }
    }
}

/// Upload `chunk`'s levels from `resident` to the coarsest: a prefix of its
/// vertices and of its indices.
pub(crate) fn upload_prefix(
    device: &wgpu::Device,
    label: &str,
    chunk: &LodChunk,
    resident: usize,
) -> GpuChunk {
    let level = chunk.levels[resident];
    let vertices = level.vertex_count as usize;
    let indices = (level.first_index + level.index_count) as usize;
    use wgpu::util::DeviceExt;
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    };
    let vertex = wgpu::BufferUsages::VERTEX;
    GpuChunk::with_levels(
        buffer(bytemuck::cast_slice(&chunk.vertices[..vertices]), vertex),
        buffer(
            bytemuck::cast_slice(&chunk.indices[..indices]),
            wgpu::BufferUsages::INDEX,
        ),
        chunk
            .colors
            .as_ref()
            .map(|c| buffer(bytemuck::cast_slice(&c[..vertices]), vertex)),
        (chunk.min, chunk.max),
        GpuLod {
            targets: buffer(bytemuck::cast_slice(&chunk.targets[..vertices]), vertex),
            levels: chunk.levels.clone(),
            resident,
        },
    )
}

/// About `triangles` of `mesh`'s triangles, its vertices merged on a grid
/// with no regard for its topology, each with its face's normal.
pub(crate) fn preview(mesh: &Mesh, triangles: usize) -> Mesh {
    let vertices = mesh.vertices();
    let identity: Vec<u32>;
    let indices = match mesh.indices() {
        Some(indices) => indices,
        None => {
            identity = (0..vertices.len() as u32).collect();
            &identity
        }
    };
    let kept = if indices.len() / 3 <= triangles {
        indices.to_vec()
    } else {
        let (sample, used) = sample(indices, vertices.len(), triangles * PREVIEW_SAMPLE);
        let local: Vec<Vertex> = used.iter().map(|&v| vertices[v as usize]).collect();
        meshopt::simplify_sloppy(&sample, &positions(&local), triangles * 3, f32::MAX, None)
            .into_iter()
            .map(|i| used[i as usize])
            .collect()
    };
    let colors = mesh.colors();
    let mut out = Vec::with_capacity(kept.len());
    let mut out_colors = Vec::with_capacity(if colors.is_some() { kept.len() } else { 0 });
    for tri in kept.chunks_exact(3) {
        let tri = [tri[0], tri[1], tri[2]];
        let corners = tri.map(|i| vertices[i as usize]);
        let p = corners.map(|v| Vec3::from(v.pos));
        let normal = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        for (corner, i) in corners.into_iter().zip(tri) {
            out.push(Vertex {
                normal: normal.into(),
                ..corner
            });
            if let Some(c) = colors {
                out_colors.push(c[i as usize]);
            }
        }
    }
    let mut preview = Mesh::custom(out, format!("{} preview", mesh.label()));
    if colors.is_some() {
        preview.set_colors(out_colors.into());
    }
    preview
}

/// How many times the preview's triangles [`preview`] simplifies from: a
/// spread of the mesh's triangles, so its time does not grow with the mesh.
const PREVIEW_SAMPLE: usize = 8;

/// Every so many of `indices`' triangles, about `count`, indexing their own
/// vertex list, and the original index of each of those vertices.
fn sample(indices: &[u32], vertex_count: usize, count: usize) -> (Vec<u32>, Vec<u32>) {
    let stride = (indices.len() / 3).div_ceil(count.max(1)).max(1);
    let mut local = vec![u32::MAX; vertex_count];
    let mut used = Vec::new();
    let mut out = Vec::with_capacity(count * 3 + 3);
    for tri in indices.chunks_exact(3).step_by(stride) {
        for &v in tri {
            let slot = &mut local[v as usize];
            if *slot == u32::MAX {
                *slot = used.len() as u32;
                used.push(v);
            }
            out.push(*slot);
        }
    }
    (out, used)
}

/// Run `f` over `items` on every core, keeping their order.
fn parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(items.len());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(i) else { break };
                let r = f(item);
                *results[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
            });
        }
    });
    results
        .into_iter()
        .filter_map(|r| r.into_inner().unwrap_or_else(|e| e.into_inner()))
        .collect()
}

fn positions(vertices: &[Vertex]) -> VertexDataAdapter<'_> {
    VertexDataAdapter::new(bytemuck::cast_slice(vertices), size_of::<Vertex>(), 0)
        .expect("ic3d: a vertex list is a whole number of vertices")
}

type Welded<'a> = (Cow<'a, [Vertex]>, Option<Cow<'a, [[u8; 4]]>>, Vec<u32>);

/// Normals of faces meeting at less than this angle (cosine of 45°) are
/// averaged where a mesh has a normal per face.
const SMOOTH_COS: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// The mesh with identical corners shared, as simplifying needs: an
/// unindexed mesh repeats each shared corner once per triangle. A mesh with
/// a normal per face shares almost none, so its normals are first smoothed
/// across gentle edges, as a scan without normals should look anyway.
fn welded(mesh: &Mesh) -> Welded<'_> {
    let vertices = mesh.vertices();
    let colors = mesh.colors();
    if let Some(indices) = mesh.indices() {
        return (
            Cow::Borrowed(vertices),
            colors.map(Cow::Borrowed),
            indices.to_vec(),
        );
    }
    if !per_face_normals(vertices) {
        let (count, remap) = shared(vertices, colors);
        if count * 2 <= vertices.len() {
            return gather(vertices, colors, count, remap);
        }
    }
    smoothed(vertices, colors)
}

/// Whether hardly any corners repeat, judged from the first triangles: a
/// mesh with a normal per face.
fn per_face_normals(vertices: &[Vertex]) -> bool {
    let sample = &vertices[..vertices.len().min(30_000)];
    let (count, _) = meshopt::generate_vertex_remap(sample, None);
    count * 2 > sample.len()
}

/// How many distinct corners `vertices` and `colors` hold, and which one
/// each is.
fn shared(vertices: &[Vertex], colors: Option<&[[u8; 4]]>) -> (usize, Vec<u32>) {
    let mut streams = vec![VertexStream::new(vertices.as_ptr())];
    if let Some(c) = colors {
        streams.push(VertexStream::new(c.as_ptr()));
    }
    meshopt::generate_vertex_remap_multi(vertices.len(), &streams, None)
}

/// The distinct corners `remap` names, as an indexed mesh.
fn gather<'a>(
    vertices: &[Vertex],
    colors: Option<&[[u8; 4]]>,
    count: usize,
    remap: Vec<u32>,
) -> Welded<'a> {
    let mut shared = vec![Vertex::zeroed(); count];
    let mut shared_colors = colors.map(|_| vec![[0_u8; 4]; count]);
    for (i, &to) in remap.iter().enumerate() {
        shared[to as usize] = vertices[i];
        if let (Some(out), Some(c)) = (&mut shared_colors, colors) {
            out[to as usize] = c[i];
        }
    }
    (Cow::Owned(shared), shared_colors.map(Cow::Owned), remap)
}

/// `vertices`, three per triangle, welded by position, each corner's
/// normal the area-weighted mean of the faces at its position that meet its
/// own face at a gentle angle; corners left alike are shared.
fn smoothed<'a>(vertices: &[Vertex], colors: Option<&[[u8; 4]]>) -> Welded<'a> {
    let at = meshopt::generate_position_remap(&positions(vertices));
    // Corners grouped by position: `start[p]..start[p + 1]` in `corners`.
    let n = vertices.len();
    let mut start = vec![0_u32; n + 1];
    for &p in &at {
        start[p as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut corners = vec![0_u32; n];
    for (c, &p) in at.iter().enumerate() {
        corners[fill[p as usize] as usize] = c as u32;
        fill[p as usize] += 1;
    }
    drop((at, fill));
    // Each face's normal scaled by its area, and its unit normal.
    let faces: Vec<(Vec3, Vec3)> = vertices
        .chunks_exact(3)
        .map(|t| {
            let p = |i: usize| Vec3::from(t[i].pos);
            let n = (p(1) - p(0)).cross(p(2) - p(0));
            (n, n.normalize_or_zero())
        })
        .collect();
    // Positions are split into ranges welded on every core, then joined.
    let ranges: Vec<std::ops::Range<usize>> = {
        let step = n.div_ceil(64).max(1);
        (0..n).step_by(step).map(|a| a..(a + step).min(n)).collect()
    };
    let parts = parallel(&ranges, |range| {
        let mut out = Vec::new();
        let mut out_colors = Vec::new();
        let mut ids = Vec::new();
        for p in range.clone() {
            let group = &corners[start[p] as usize..start[p + 1] as usize];
            let first = out.len();
            for &c in group {
                let c = c as usize;
                let unit = faces.get(c / 3).map_or(Vec3::ZERO, |f| f.1);
                let mut sum = Vec3::ZERO;
                for &d in group {
                    if let Some(&(area, other)) = faces.get(d as usize / 3) {
                        if other.dot(unit) >= SMOOTH_COS {
                            sum += area;
                        }
                    }
                }
                let mut vertex = vertices[c];
                if let Some(normal) = sum.try_normalize() {
                    vertex.normal = normal.into();
                }
                let color = colors.map_or([0; 4], |cs| cs[c]);
                let same = (first..out.len()).find(|&i| out[i] == vertex && out_colors[i] == color);
                let id = same.unwrap_or_else(|| {
                    out.push(vertex);
                    out_colors.push(color);
                    out.len() - 1
                });
                ids.push((c as u32, id as u32));
            }
        }
        (out, out_colors, ids)
    });
    let total = parts.iter().map(|p| p.0.len()).sum();
    let mut out = Vec::with_capacity(total);
    let mut out_colors = colors.map(|_| Vec::with_capacity(total));
    let mut remap = vec![0_u32; n];
    for (vertices, part_colors, ids) in parts {
        let offset = out.len() as u32;
        for (c, id) in ids {
            remap[c as usize] = offset + id;
        }
        out.extend(vertices);
        if let Some(oc) = &mut out_colors {
            oc.extend(part_colors);
        }
    }
    (Cow::Owned(out), out_colors.map(Cow::Owned), remap)
}

/// Build one chunk's levels from `part`, triangles indexing `all`.
fn chunk(all: &[Vertex], colors: Option<&[[u8; 4]]>, part: &[u32]) -> LodChunk {
    // The chunk's own vertices, in first-use order.
    let mut local = HashMap::with_capacity(part.len() / 2);
    let mut vertices = Vec::new();
    let finest: Vec<u32> = part
        .iter()
        .map(|&i| {
            *local.entry(i).or_insert_with(|| {
                vertices.push(all[i as usize]);
                (vertices.len() - 1) as u32
            })
        })
        .collect();
    let mut order: Vec<u32> = vec![0; vertices.len()];
    for (&global, &l) in &local {
        order[l as usize] = global;
    }
    let adapter = positions(&vertices);

    // Halve until the locked border stops it. Each level is simplified from
    // the last, so a level's vertices are a subset of the finer one's, and
    // its error is the sum of the steps'.
    let mut levels = vec![finest];
    let mut errors = vec![0.0_f32];
    while levels.len() < MAX_LEVELS {
        let current = &levels[levels.len() - 1];
        if current.len() / 3 <= MIN_TRIANGLES {
            break;
        }
        let target = current.len() / 6 * 3;
        let mut error = 0.0;
        let next = meshopt::simplify(
            current,
            &adapter,
            target,
            f32::MAX,
            SimplifyOptions::LockBorder | SimplifyOptions::ErrorAbsolute,
            Some(&mut error),
        );
        #[allow(clippy::cast_precision_loss)]
        if next.is_empty() || next.len() as f32 > current.len() as f32 * MIN_REDUCTION {
            break;
        }
        errors.push(errors[errors.len() - 1] + error);
        levels.push(next);
    }

    // The last level each vertex appears in.
    let mut last = vec![0_u8; vertices.len()];
    for (k, level) in levels.iter().enumerate() {
        for &i in level {
            last[i as usize] = k as u8;
        }
    }
    let coarsest = (levels.len() - 1) as u8;
    let mut targets: Vec<[f32; 4]> = vertices
        .iter()
        .map(|v| [v.pos[0], v.pos[1], v.pos[2], -1.0])
        .collect();
    for (k, level) in levels.iter().enumerate().take(levels.len() - 1) {
        let target = nearest_kept(&vertices, level, |v| last[v] > k as u8);
        for (v, t) in target {
            let p = vertices[t as usize].pos;
            targets[v as usize] = [p[0], p[1], p[2], f32::from(k as u8)];
        }
    }
    for (v, t) in targets.iter_mut().enumerate() {
        if last[v] == coarsest {
            t[3] = -1.0;
        }
    }

    // Coarse vertices first, so each level uses a prefix of the list.
    let mut by_level: Vec<u32> = (0..vertices.len() as u32).collect();
    by_level.sort_by_key(|&v| Reverse(last[v as usize]));
    let mut new_index = vec![0_u32; vertices.len()];
    for (n, &v) in by_level.iter().enumerate() {
        new_index[v as usize] = n as u32;
    }
    let pick = |v: &u32| *v as usize;
    let out_vertices = by_level.iter().map(|v| vertices[pick(v)]).collect();
    let out_targets = by_level.iter().map(|v| targets[pick(v)]).collect();
    let out_colors = colors.map(|c| {
        by_level
            .iter()
            .map(|v| c[order[pick(v)] as usize])
            .collect()
    });

    let mut indices = Vec::with_capacity(levels.iter().map(Vec::len).sum());
    let mut table = vec![
        LodLevel {
            first_index: 0,
            index_count: 0,
            vertex_count: 0,
            error: 0.0,
        };
        levels.len()
    ];
    for (k, level) in levels.iter().enumerate().rev() {
        let mut level: Vec<u32> = level.iter().map(|&i| new_index[i as usize]).collect();
        let used = last.iter().filter(|&&l| usize::from(l) >= k).count();
        meshopt::optimize_vertex_cache_in_place(&mut level, used);
        table[k] = LodLevel {
            first_index: indices.len() as u32,
            index_count: level.len() as u32,
            vertex_count: used as u32,
            error: errors[k],
        };
        indices.extend(level);
    }

    let (min, max) = vertices.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(min, max), v| (min.min(v.pos.into()), max.max(v.pos.into())),
    );
    LodChunk {
        vertices: out_vertices,
        colors: out_colors,
        targets: out_targets,
        indices,
        levels: table,
        min,
        max,
    }
}

/// For each vertex of `level` the next level drops, the nearest one it
/// keeps, walking the level's edges: where the vertex collapsed to, or near.
fn nearest_kept(
    vertices: &[Vertex],
    level: &[u32],
    kept: impl Fn(usize) -> bool,
) -> Vec<(u32, u32)> {
    let n = vertices.len();
    // Edges as adjacency lists in one array.
    let mut degree = vec![0_u32; n + 1];
    for &i in level {
        degree[i as usize + 1] += 2;
    }
    for i in 0..n {
        degree[i + 1] += degree[i];
    }
    let mut fill = degree.clone();
    let mut neighbours = vec![0_u32; level.len() * 2];
    for tri in level.chunks_exact(3) {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            for (from, to) in [(a, b), (b, a)] {
                neighbours[fill[from as usize] as usize] = to;
                fill[from as usize] += 1;
            }
        }
    }
    let pos = |i: u32| Vec3::from(vertices[i as usize].pos);
    let mut distance = vec![f32::INFINITY; n];
    let mut source = vec![u32::MAX; n];
    let mut queue = BinaryHeap::new();
    let mut seen = vec![false; n];
    for &i in level {
        let v = i as usize;
        if seen[v] {
            continue;
        }
        seen[v] = true;
        if kept(v) {
            distance[v] = 0.0;
            source[v] = i;
            queue.push(Reverse((0_u32, i)));
        }
    }
    // Distances are non-negative, so their bits order like the floats.
    while let Some(Reverse((d, v))) = queue.pop() {
        let d = f32::from_bits(d);
        if d > distance[v as usize] {
            continue;
        }
        let range = degree[v as usize] as usize..degree[v as usize + 1] as usize;
        for &u in &neighbours[range] {
            let through = d + pos(v).distance(pos(u));
            if through < distance[u as usize] {
                distance[u as usize] = through;
                source[u as usize] = source[v as usize];
                queue.push(Reverse((through.to_bits(), u)));
            }
        }
    }
    (0..n)
        .filter(|&v| seen[v] && !kept(v) && source[v] != u32::MAX)
        .map(|v| (v as u32, source[v]))
        .collect()
}

#[cfg(test)]
#[path = "lod_tests.rs"]
mod tests;
