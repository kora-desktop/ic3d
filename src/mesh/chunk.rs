//! Splitting a mesh into pieces whose GPU buffers each fit the device's
//! limit, with a box around each piece for culling.

use super::lod_level::LodLevel;
use super::Mesh;
use crate::pipeline::gpu_types::Vertex;
use glam::Vec3;
use iced::wgpu;
use std::borrow::Cow;

/// The most triangles one chunk holds.
pub(crate) const CHUNK_TRIANGLES: usize = 1 << 18;

/// Triangles per chunk for a device whose buffers hold `max_buffer_size`
/// bytes: three unshared vertices per triangle must fit.
pub(crate) fn triangles_per_chunk(max_buffer_size: u64) -> usize {
    let per_triangle = 3 * std::mem::size_of::<Vertex>() as u64;
    let by_limit = usize::try_from(max_buffer_size / per_triangle).unwrap_or(usize::MAX);
    by_limit.clamp(1, CHUNK_TRIANGLES)
}

/// One piece of a mesh, ready to upload.
#[derive(Debug)]
pub(crate) struct Piece<'a> {
    pub vertices: Cow<'a, [Vertex]>,
    /// Indices into this piece's own vertices.
    pub indices: Option<Vec<u32>>,
    /// A colour per vertex of this piece, when the mesh has colours.
    pub colors: Option<Cow<'a, [[u8; 4]]>>,
    pub min: Vec3,
    pub max: Vec3,
}

/// Call `each` with `mesh` cut into pieces of at most `per_chunk` triangles,
/// in draw order. An empty mesh gives one empty piece.
pub(crate) fn split(mesh: &Mesh, per_chunk: usize, mut each: impl FnMut(Piece<'_>)) {
    let per_chunk = per_chunk.max(1);
    let colors = mesh.colors();
    let Some(indices) = mesh.indices() else {
        let vertices = mesh.vertices();
        if vertices.is_empty() {
            each(piece(
                Cow::Borrowed(vertices),
                None,
                colors.map(Cow::Borrowed),
            ));
        }
        let size = per_chunk * 3;
        for (i, part) in vertices.chunks(size).enumerate() {
            let colors = colors.map(|c| Cow::Borrowed(&c[i * size..i * size + part.len()]));
            each(piece(Cow::Borrowed(part), None, colors));
        }
        return;
    };
    if indices.is_empty() {
        let colors = colors.map(|_| Cow::Borrowed(&[][..]));
        each(piece(Cow::Borrowed(&[]), Some(Vec::new()), colors));
        return;
    }
    let all = mesh.vertices();
    // Where each of the mesh's vertices sits in the current piece.
    let mut local = vec![u32::MAX; all.len()];
    for part in indices.chunks(per_chunk * 3) {
        let mut vertices = Vec::new();
        let mut piece_colors = Vec::new();
        let mut remapped = Vec::with_capacity(part.len());
        for &i in part {
            let slot = &mut local[i as usize];
            if *slot == u32::MAX {
                *slot = vertices.len() as u32;
                vertices.push(all[i as usize]);
                if let Some(c) = colors {
                    piece_colors.push(c[i as usize]);
                }
            }
            remapped.push(*slot);
        }
        for &i in part {
            local[i as usize] = u32::MAX;
        }
        let piece_colors = colors.map(|_| Cow::Owned(piece_colors));
        each(piece(Cow::Owned(vertices), Some(remapped), piece_colors));
    }
}

fn piece<'a>(
    vertices: Cow<'a, [Vertex]>,
    indices: Option<Vec<u32>>,
    colors: Option<Cow<'a, [[u8; 4]]>>,
) -> Piece<'a> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for v in vertices.iter() {
        let p = Vec3::from(v.pos);
        min = min.min(p);
        max = max.max(p);
    }
    Piece {
        vertices,
        indices,
        colors,
        min,
        max,
    }
}

/// One uploaded piece: its buffers, how many vertices or indices it draws,
/// and the box around it in the mesh's own space.
pub(crate) struct GpuChunk {
    vertices: wgpu::Buffer,
    indices: Option<wgpu::Buffer>,
    colors: Option<wgpu::Buffer>,
    first: u32,
    count: u32,
    min: Vec3,
    max: Vec3,
    lod: Option<GpuLod>,
}

/// A chunk's levels of detail: its morph targets and where each level's
/// triangles are, finest first.
pub(crate) struct GpuLod {
    pub targets: wgpu::Buffer,
    pub levels: Vec<LodLevel>,
    /// The finest level on the GPU; finer ones are not uploaded.
    pub resident: usize,
}

impl GpuChunk {
    pub(crate) fn upload(device: &wgpu::Device, label: &str, piece: &Piece<'_>) -> Self {
        use wgpu::util::DeviceExt;
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(&piece.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = piece.indices.as_ref().map(|indices| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(indices),
                usage: wgpu::BufferUsages::INDEX,
            })
        });
        let colors = piece.colors.as_ref().map(|colors| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(colors),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let count = piece
            .indices
            .as_ref()
            .map_or(piece.vertices.len(), Vec::len);
        Self {
            vertices,
            indices,
            colors,
            first: 0,
            count: u32::try_from(count).unwrap_or(u32::MAX),
            min: piece.min,
            max: piece.max,
            lod: None,
        }
    }

    /// A chunk drawn from `indices` at the levels in `lod`; it draws the
    /// finest level unless a draw picks another.
    #[cfg(feature = "lod")]
    pub(crate) fn with_levels(
        vertices: wgpu::Buffer,
        indices: wgpu::Buffer,
        colors: Option<wgpu::Buffer>,
        bounds: (Vec3, Vec3),
        lod: GpuLod,
    ) -> Self {
        let finest = lod.levels.get(lod.resident).copied();
        Self {
            vertices,
            indices: Some(indices),
            colors,
            first: finest.map_or(0, |l| l.first_index),
            count: finest.map_or(0, |l| l.index_count),
            min: bounds.0,
            max: bounds.1,
            lod: Some(lod),
        }
    }

    /// The chunk's levels of detail, when it has them.
    pub(crate) fn lod(&self) -> Option<&GpuLod> {
        self.lod.as_ref()
    }

    /// The first index of what [`Self::count`] counts.
    pub(crate) fn first(&self) -> u32 {
        self.first
    }

    pub(crate) fn vertices(&self) -> &wgpu::Buffer {
        &self.vertices
    }

    pub(crate) fn indices(&self) -> Option<&wgpu::Buffer> {
        self.indices.as_ref()
    }

    pub(crate) fn colors(&self) -> Option<&wgpu::Buffer> {
        self.colors.as_ref()
    }

    /// Vertices to draw, or indices when the chunk has an index buffer.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The box around the chunk in the mesh's space; empty when min > max.
    pub(crate) fn bounds(&self) -> (Vec3, Vec3) {
        (self.min, self.max)
    }
}

#[cfg(test)]
#[path = "chunk_tests.rs"]
mod tests;
