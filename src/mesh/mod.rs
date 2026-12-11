//! Mesh data, primitive geometry builders, and SVG path parsing.

mod arrow;
pub(crate) mod chunk;
mod cone;
mod cube;
mod cylinder;
mod hex_column;
#[cfg(feature = "lod")]
mod lod;
pub(crate) mod lod_level;
mod plane;
mod sphere;
#[cfg(feature = "lod")]
mod stream;
pub mod svg;
mod torus;

#[cfg(feature = "lod")]
pub use lod::LodMesh;
#[cfg(feature = "lod")]
pub use stream::{stream, StreamBudget, StreamStats};

use crate::pipeline::gpu_types::Vertex;
use iced::wgpu;
use std::sync::Arc;

/// A CPU-side mesh: a named list of vertices (triangle list topology),
/// optionally with an index list that names each triangle's three corners.
///
/// The vertices are shared, so a clone is cheap: a scene can hand the same
/// large mesh to every frame without copying it.
#[derive(Debug, Clone)]
pub struct Mesh {
    vertices: Arc<[Vertex]>,
    indices: Option<Arc<[u32]>>,
    colors: Option<Arc<[[u8; 4]]>>,
    label: String,
    fingerprint: u64,
}

impl Mesh {
    /// Create a mesh from pre-built vertices.
    #[must_use]
    pub fn custom(vertices: Vec<Vertex>, label: impl Into<String>) -> Self {
        let fingerprint = fingerprint(&vertices, &[]);
        Self {
            vertices: vertices.into(),
            indices: None,
            colors: None,
            label: label.into(),
            fingerprint,
        }
    }

    /// Create a mesh whose triangles are `indices` into `vertices`, three per
    /// triangle, so corners shared by several triangles are stored once. A
    /// triangle naming a vertex past the end is dropped.
    #[must_use]
    pub fn indexed(vertices: Vec<Vertex>, mut indices: Vec<u32>, label: impl Into<String>) -> Self {
        let count = vertices.len();
        let fits = |i: &u32| (*i as usize) < count;
        if !indices.len().is_multiple_of(3) || !indices.iter().all(fits) {
            indices = indices
                .chunks_exact(3)
                .filter(|tri| tri.iter().all(fits))
                .flatten()
                .copied()
                .collect();
        }
        let fingerprint = fingerprint(&vertices, &indices);
        Self {
            vertices: vertices.into(),
            indices: Some(indices.into()),
            colors: None,
            label: label.into(),
            fingerprint,
        }
    }

    /// The same mesh with a colour per vertex (linear RGBA, one per stored
    /// vertex), multiplied into the surface colour. A list of another length
    /// is ignored.
    #[must_use]
    pub fn with_colors(mut self, colors: &[[f32; 4]]) -> Self {
        if colors.len() != self.vertices.len() {
            return self;
        }
        self.set_colors(colors.iter().map(|c| encode_color(*c)).collect());
        self
    }

    /// Keep `colors` and mix a sample of them into the fingerprint.
    fn set_colors(&mut self, colors: Arc<[[u8; 4]]>) {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.fingerprint.hash(&mut hasher);
        let step = (colors.len() / 16).max(1);
        for c in colors.iter().step_by(step).take(16) {
            c.hash(&mut hasher);
        }
        self.fingerprint = hasher.finish();
        self.colors = Some(colors);
    }

    /// The vertex colours, sRGB-encoded bytes with straight alpha, one per
    /// stored vertex, when the mesh has them.
    #[must_use]
    pub fn colors(&self) -> Option<&[[u8; 4]]> {
        self.colors.as_deref()
    }

    /// A cheap key for the mesh's content: its length and a sample of its
    /// vertices. The widget uploads a mesh again only when its key changes, so
    /// a primitive rebuilt every frame stays on the GPU, while another model
    /// with the same vertex count replaces it.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// A copy whose UVs are each triangle corner's barycentric coordinate,
    /// `(1, 0)`, `(0, 1)` and `(0, 0)`, for a fragment shader that draws edges.
    ///
    /// Corners can no longer be shared, so an indexed mesh comes back without
    /// indices, three vertices per triangle.
    #[must_use]
    pub fn with_barycentric_uv(&self) -> Self {
        const CORNERS: [[f32; 2]; 3] = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
        let vertices = self
            .corners()
            .enumerate()
            .map(|(i, c)| Vertex {
                uv: CORNERS[i % 3],
                ..self.vertices[c]
            })
            .collect();
        let mut mesh = Self::custom(vertices, self.label.clone());
        if let Some(colors) = &self.colors {
            mesh.set_colors(self.corners().map(|c| colors[c]).collect());
        }
        mesh
    }

    /// Number of vertices stored. Without indices that is three per triangle.
    #[must_use]
    pub fn vertex_count(&self) -> u32 {
        self.vertices.len() as u32
    }

    /// Number of triangles drawn.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices
            .as_ref()
            .map_or(self.vertices.len(), |i| i.len())
            / 3
    }

    /// The index list, three per triangle, when the mesh has one.
    #[must_use]
    pub fn indices(&self) -> Option<&[u32]> {
        self.indices.as_deref()
    }

    /// Every triangle's three corners, in draw order.
    pub fn triangles(&self) -> impl Iterator<Item = [Vertex; 3]> + '_ {
        let count = self.triangle_count();
        (0..count).map(move |t| {
            let corner = |c: usize| match &self.indices {
                Some(indices) => self.vertices[indices[t * 3 + c] as usize],
                None => self.vertices[t * 3 + c],
            };
            [corner(0), corner(1), corner(2)]
        })
    }

    /// The stored vertex at each triangle corner, in draw order.
    fn corners(&self) -> impl Iterator<Item = usize> + '_ {
        let count = self.triangle_count() * 3;
        (0..count).map(move |i| match &self.indices {
            Some(indices) => indices[i] as usize,
            None => i,
        })
    }

    /// Vertex data.
    #[must_use]
    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    /// Debug label.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Upload the vertex list to one GPU buffer. A mesh bigger than the
    /// device's buffer limit fails here; [`Self::upload`] splits it instead.
    #[must_use]
    pub fn to_buffer(&self, device: &wgpu::Device) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&self.label),
            contents: bytemuck::cast_slice(&self.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        })
    }

    /// Upload this mesh to the GPU, producing a [`MeshBuffer`] that tracks
    /// the vertex count automatically.
    ///
    /// A large mesh is split into chunks of at most
    /// [`MeshBuffer::CHUNK_TRIANGLES`] triangles, each in buffers under the
    /// device's size limit, so any size uploads and off-screen chunks can be
    /// skipped. Use with [`RenderPipeline3D::draw_all()`](crate::RenderPipeline3D::draw_all).
    #[must_use]
    pub fn upload(&self, device: &wgpu::Device) -> MeshBuffer {
        let per_chunk = chunk::triangles_per_chunk(device.limits().max_buffer_size);
        let mut chunks = Vec::new();
        chunk::split(self, per_chunk, |piece| {
            chunks.push(chunk::GpuChunk::upload(device, &self.label, &piece));
        });
        MeshBuffer {
            chunks,
            vertex_count: self.vertex_count(),
            fingerprint: self.fingerprint,
            #[cfg(feature = "lod")]
            source: None,
        }
    }

    /// Build levels of detail for this mesh (see [`LodMesh`]). Slow for a
    /// large mesh: draw the mesh itself first and build this on a worker.
    #[cfg(feature = "lod")]
    #[must_use]
    pub fn lod(&self) -> LodMesh {
        LodMesh::build(self)
    }

    /// A rough copy of about `triangles` triangles, quick to make from any
    /// mesh (vertices merged on a grid), to show while [`Self::lod`] runs.
    #[cfg(feature = "lod")]
    #[must_use]
    pub fn preview(&self, triangles: usize) -> Mesh {
        lod::preview(self, triangles)
    }

    /// Create a mirrored copy of this mesh along the Y axis.
    ///
    /// Negates Y components of positions and normals, then reverses triangle
    /// winding order to maintain correct face orientation. Useful for creating
    /// "inverted" variants of symmetric geometry.
    #[must_use]
    pub fn mirror_y(&self) -> Self {
        let mut verts = self.vertices.to_vec();
        for v in &mut verts {
            v.pos[1] = -v.pos[1];
            v.normal[1] = -v.normal[1];
        }
        let label = format!("{} (mirror_y)", self.label);
        // Reverse winding order for each triangle
        if let Some(indices) = &self.indices {
            let mut indices = indices.to_vec();
            for tri in indices.chunks_exact_mut(3) {
                tri.swap(1, 2);
            }
            let mut mesh = Self::indexed(verts, indices, label);
            if let Some(colors) = &self.colors {
                mesh.set_colors(colors.clone());
            }
            return mesh;
        }
        for tri in verts.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
        let mut mesh = Self::custom(verts, label);
        if let Some(colors) = &self.colors {
            let mut colors = colors.to_vec();
            for tri in colors.chunks_exact_mut(3) {
                tri.swap(1, 2);
            }
            mesh.set_colors(colors.into());
        }
        mesh
    }
}

/// Incremental mesh construction with convenience methods for triangles and quads.
///
/// ```rust,ignore
/// let mesh = MeshBuilder::new("my mesh")
///     .triangle([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
///     .quad([0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0])
///     .build();
/// ```
pub struct MeshBuilder {
    vertices: Vec<Vertex>,
    label: String,
}

impl MeshBuilder {
    /// Create a new empty builder with the given debug label.
    #[must_use]
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            vertices: Vec::new(),
            label: label.into(),
        }
    }

    /// Push a single triangle. Normal is computed automatically from the
    /// cross product of edges `ab` and `ac`.
    #[must_use]
    pub fn triangle(self, a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Self {
        let n = face_normal(a, b, c);
        self.triangle_with_normal(a, b, c, n)
    }

    /// Push a single triangle with an explicit normal override.
    #[must_use]
    pub fn triangle_with_normal(
        mut self,
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        normal: [f32; 3],
    ) -> Self {
        self.vertices.push(Vertex {
            pos: a,
            normal,
            uv: [0.5, 0.0],
        });
        self.vertices.push(Vertex {
            pos: b,
            normal,
            uv: [0.0, 1.0],
        });
        self.vertices.push(Vertex {
            pos: c,
            normal,
            uv: [1.0, 1.0],
        });
        self
    }

    /// Push a quad (two triangles). Normal is computed automatically from
    /// the cross product of edges `ab` and `ac`.
    ///
    /// Vertices: `a → b → c → d` (CCW winding).
    /// Produces triangles `(a, b, c)` and `(a, c, d)`.
    #[must_use]
    pub fn quad(self, a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]) -> Self {
        let n = face_normal(a, b, c);
        self.quad_with_normal(n, a, b, c, d)
    }

    /// Push a quad (two triangles) with an explicit normal override.
    ///
    /// Vertices: `a → b → c → d` (CCW winding).
    /// UVs: a=(0,0), b=(1,0), c=(1,1), d=(0,1).
    #[must_use]
    pub fn quad_with_normal(
        mut self,
        normal: [f32; 3],
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        d: [f32; 3],
    ) -> Self {
        self.vertices.push(Vertex {
            pos: a,
            normal,
            uv: [0.0, 0.0],
        });
        self.vertices.push(Vertex {
            pos: b,
            normal,
            uv: [1.0, 0.0],
        });
        self.vertices.push(Vertex {
            pos: c,
            normal,
            uv: [1.0, 1.0],
        });
        self.vertices.push(Vertex {
            pos: a,
            normal,
            uv: [0.0, 0.0],
        });
        self.vertices.push(Vertex {
            pos: c,
            normal,
            uv: [1.0, 1.0],
        });
        self.vertices.push(Vertex {
            pos: d,
            normal,
            uv: [0.0, 1.0],
        });
        self
    }

    /// Extrude a convex polygon along the Z axis.
    ///
    /// `points` are 2D `[x, y]` vertices of the polygon outline (CCW winding
    /// when viewed from +Z). The polygon is placed at `z = depth` (top face)
    /// and extruded down to `z = 0` (side walls only — no bottom cap).
    ///
    /// The top face is fan-triangulated from the first vertex. Each edge
    /// produces a side-wall quad connecting top to bottom.
    ///
    /// ```rust,ignore
    /// let prism = MeshBuilder::new("prism")
    ///     .extrude(&[[0.0, 0.5], [-0.5, -0.25], [0.5, -0.25]], 1.0)
    ///     .build();
    /// ```
    #[must_use]
    pub fn extrude(mut self, points: &[[f32; 2]], depth: f32) -> Self {
        assert!(points.len() >= 3, "extrude requires at least 3 points");

        // Build top and bottom vertex rings
        let top: Vec<[f32; 3]> = points.iter().map(|p| [p[0], p[1], depth]).collect();
        let bot: Vec<[f32; 3]> = points.iter().map(|p| [p[0], p[1], 0.0]).collect();

        // Top face: fan triangulation from vertex 0
        for i in 1..top.len() - 1 {
            self = self.triangle(top[0], top[i], top[i + 1]);
        }

        // Side walls: one quad per edge, wound so normals face outward.
        // (bot→top order matches extrude_walls for consistency.)
        let n = top.len();
        for i in 0..n {
            let j = (i + 1) % n;
            self = self.quad(bot[i], bot[j], top[j], top[i]);
        }

        self
    }

    /// Extrude side walls only for a 2D polygon ring.
    ///
    /// Creates one quad per edge, connecting the top ring at `z = depth` to
    /// the bottom ring at `z = 0`. Unlike [`extrude`](Self::extrude), this
    /// does **not** add a top-face cap — use it when you triangulate the
    /// top face separately (e.g. with earcut for concave polygons).
    ///
    /// ```rust,ignore
    /// // Triangulate top face externally, then add walls:
    /// let builder = MeshBuilder::new("shape")
    ///     .triangle(a, b, c)  // from earcut
    ///     .extrude_walls(&outline, 0.5);
    /// ```
    #[must_use]
    pub fn extrude_walls(mut self, ring: &[[f32; 2]], depth: f32) -> Self {
        let n = ring.len();
        for i in 0..n {
            let j = (i + 1) % n;
            self = self.quad(
                [ring[i][0], ring[i][1], 0.0],
                [ring[j][0], ring[j][1], 0.0],
                [ring[j][0], ring[j][1], depth],
                [ring[i][0], ring[i][1], depth],
            );
        }
        self
    }

    /// Triangulate a concave 2D polygon and add the top face at `z = depth`.
    ///
    /// Uses earcut for robust concave/self-intersecting polygon support.
    /// Unlike [`extrude`](Self::extrude) (which uses fan triangulation for
    /// convex shapes only), this works with any simple polygon.
    ///
    /// If triangulation fails (degenerate polygon), a warning is logged and
    /// the builder is returned unchanged (no faces added).
    ///
    /// Does **not** add side walls — chain with
    /// [`extrude_walls`](Self::extrude_walls) for a full extruded shape.
    ///
    /// ```rust,ignore
    /// let mesh = MeshBuilder::new("L-shape")
    ///     .triangulate(&concave_ring, 0.5)
    ///     .extrude_walls(&concave_ring, 0.5)
    ///     .build();
    /// ```
    #[allow(clippy::cast_possible_truncation)]
    #[must_use]
    pub fn triangulate(mut self, ring: &[[f32; 2]], depth: f32) -> Self {
        let coords: Vec<f64> = ring
            .iter()
            .flat_map(|p| [f64::from(p[0]), f64::from(p[1])])
            .collect();
        let indices = match earcutr::earcut(&coords, &[], 2) {
            Ok(idx) => idx,
            Err(e) => {
                tracing::warn!("earcut triangulation failed: {e}");
                return self;
            }
        };
        for chunk in indices.chunks(3) {
            let (i0, i1, i2) = (chunk[0], chunk[1], chunk[2]);
            self = self.triangle(
                [coords[i0 * 2] as f32, coords[i0 * 2 + 1] as f32, depth],
                [coords[i1 * 2] as f32, coords[i1 * 2 + 1] as f32, depth],
                [coords[i2 * 2] as f32, coords[i2 * 2 + 1] as f32, depth],
            );
        }
        self
    }

    /// Triangulate a 2D polygon with holes and add the top face at `z = depth`.
    ///
    /// `outer` is the outer boundary ring. `holes` is a slice of inner hole
    /// rings that will be subtracted. Uses earcut for triangulation.
    ///
    /// If triangulation fails (degenerate polygon), a warning is logged and
    /// the builder is returned unchanged (no faces added).
    ///
    /// Does **not** add side walls — chain with
    /// [`extrude_walls`](Self::extrude_walls) for each ring.
    ///
    /// ```rust,ignore
    /// let mesh = MeshBuilder::new("O-shape")
    ///     .triangulate_with_holes(&outer, &[&inner], 0.1)
    ///     .extrude_walls(&outer, 0.1)
    ///     .extrude_walls(&inner, 0.1)
    ///     .build();
    /// ```
    #[allow(clippy::cast_possible_truncation)]
    #[must_use]
    pub fn triangulate_with_holes(
        mut self,
        outer: &[[f32; 2]],
        holes: &[&[[f32; 2]]],
        depth: f32,
    ) -> Self {
        let mut coords: Vec<f64> =
            Vec::with_capacity((outer.len() + holes.iter().map(|h| h.len()).sum::<usize>()) * 2);
        for pt in outer {
            coords.push(f64::from(pt[0]));
            coords.push(f64::from(pt[1]));
        }
        let mut hole_indices = Vec::with_capacity(holes.len());
        for hole in holes {
            hole_indices.push(coords.len() / 2);
            for pt in *hole {
                coords.push(f64::from(pt[0]));
                coords.push(f64::from(pt[1]));
            }
        }
        let indices = match earcutr::earcut(&coords, &hole_indices, 2) {
            Ok(idx) => idx,
            Err(e) => {
                tracing::warn!("earcut triangulation with holes failed: {e}");
                return self;
            }
        };
        for chunk in indices.chunks(3) {
            let (i0, i1, i2) = (chunk[0], chunk[1], chunk[2]);
            self = self.triangle(
                [coords[i0 * 2] as f32, coords[i0 * 2 + 1] as f32, depth],
                [coords[i1 * 2] as f32, coords[i1 * 2 + 1] as f32, depth],
                [coords[i2 * 2] as f32, coords[i2 * 2 + 1] as f32, depth],
            );
        }
        self
    }

    /// Consume the builder and produce the final [`Mesh`].
    #[must_use]
    pub fn build(self) -> Mesh {
        Mesh::custom(self.vertices, self.label)
    }
}

/// A linear colour as sRGB-encoded bytes, alpha kept straight.
fn encode_color(c: [f32; 4]) -> [u8; 4] {
    let srgb = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        let e = if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let byte = (e * 255.0).round() as u8;
        byte
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let alpha = (c[3].clamp(0.0, 1.0) * 255.0).round() as u8;
    [srgb(c[0]), srgb(c[1]), srgb(c[2]), alpha]
}

/// Mix the counts and up to 16 evenly spaced vertices and indices into one key.
fn fingerprint(vertices: &[Vertex], indices: &[u32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    vertices.len().hash(&mut hasher);
    indices.len().hash(&mut hasher);
    let step = (vertices.len() / 16).max(1);
    for v in vertices.iter().step_by(step).take(16) {
        bytemuck::bytes_of(v).hash(&mut hasher);
    }
    let step = (indices.len() / 16).max(1);
    for i in indices.iter().step_by(step).take(16) {
        i.hash(&mut hasher);
    }
    hasher.finish()
}

/// Compute a unit face normal from three vertices via cross product.
#[must_use]
fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let nx = ab[1] * ac[2] - ab[2] * ac[1];
    let ny = ab[2] * ac[0] - ab[0] * ac[2];
    let nz = ab[0] * ac[1] - ab[1] * ac[0];
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len < 1e-10 {
        [0.0, 0.0, 1.0]
    } else {
        [nx / len, ny / len, nz / len]
    }
}

/// An uploaded mesh ready for GPU rendering.
///
/// Created via [`Mesh::upload()`]. Tracks the vertex buffer and count together
/// so consumers don't need to manage them separately.
///
/// ```rust,ignore
/// let cube = Mesh::cube(1.0).upload(device);
/// // later, in render():
/// pipeline.draw(&cube, 0..instance_count)
/// ```
pub struct MeshBuffer {
    chunks: Vec<chunk::GpuChunk>,
    vertex_count: u32,
    fingerprint: u64,
    /// The levels a streamed mesh uploads from.
    #[cfg(feature = "lod")]
    source: Option<LodMesh>,
}

impl MeshBuffer {
    /// The same buffer standing in for the mesh with `fingerprint`.
    #[cfg(feature = "lod")]
    #[must_use]
    pub(crate) fn with_fingerprint(mut self, fingerprint: u64) -> Self {
        self.fingerprint = fingerprint;
        self
    }

    /// Whether [`stream`] manages this buffer's levels.
    #[must_use]
    pub fn is_streamed(&self) -> bool {
        #[cfg(feature = "lod")]
        return self.source.is_some();
        #[cfg(not(feature = "lod"))]
        false
    }

    /// The most triangles one chunk holds: small enough to skip the parts of
    /// a large model that are off screen, large enough to keep draws few.
    pub const CHUNK_TRIANGLES: usize = chunk::CHUNK_TRIANGLES;

    /// The first chunk's GPU vertex buffer: the whole mesh unless it has
    /// more than one chunk ([`Self::chunk_count`]).
    #[must_use]
    pub fn buffer(&self) -> &wgpu::Buffer {
        self.chunks[0].vertices()
    }

    /// How many chunks the mesh was split into.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub(crate) fn chunks(&self) -> &[chunk::GpuChunk] {
        &self.chunks
    }

    /// Number of vertices in this mesh.
    #[must_use]
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// The [`Mesh::fingerprint`] of the mesh this buffer holds.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
}

#[cfg(test)]
#[path = "mesh_tests.rs"]
mod tests;
