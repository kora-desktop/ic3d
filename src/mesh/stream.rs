//! Streaming levels of detail to the GPU under a memory budget: every
//! chunk's coarsest level at once, finer levels as the view comes close, and
//! detail dropped from the chunks least on screen when the budget is full.

use super::lod::{upload_prefix, LodChunk, LodMesh};
use super::lod_level::pick;
use super::MeshBuffer;
use crate::pipeline::lod::{chunk_pixels, LodView};
use glam::Mat4;
use iced::wgpu;

/// Levels are fetched as if the chunk were this many times larger on
/// screen, one level ahead of need, so they arrive before the view needs them.
const PREFETCH: f32 = 2.0;

/// How much GPU memory streamed meshes may hold, and how much to upload in
/// one frame so a frame never stalls on a large upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamBudget {
    resident_bytes: u64,
    upload_bytes: u64,
}

impl StreamBudget {
    /// At most `resident_bytes` of geometry on the GPU, and `upload_bytes`
    /// uploaded per [`stream`] call (one chunk more when nothing else fits).
    #[must_use]
    pub const fn new(resident_bytes: u64, upload_bytes: u64) -> Self {
        Self {
            resident_bytes,
            upload_bytes,
        }
    }

    /// The most geometry kept on the GPU, in bytes.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
}

impl Default for StreamBudget {
    /// 768 MiB resident, 48 MiB a frame: a laptop's integrated GPU.
    fn default() -> Self {
        Self::new(768 << 20, 48 << 20)
    }
}

/// What one [`stream`] call found and did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StreamStats {
    /// Geometry on the GPU after the call, in bytes.
    pub resident_bytes: u64,
    /// Bytes uploaded by the call.
    pub uploaded_bytes: u64,
    /// Chunks still coarser than the view wants.
    pub pending: usize,
    /// Streamed chunks looked at.
    pub chunks: usize,
}

impl LodMesh {
    /// Upload only each chunk's coarsest level, a small part of the mesh
    /// that draws at once; [`stream`] brings in finer levels as needed.
    #[must_use]
    pub fn upload_streaming(&self, device: &wgpu::Device) -> MeshBuffer {
        let mut buffer = self.upload_from(device, |chunk| chunk.levels.len() - 1);
        buffer.source = Some(self.clone());
        buffer
    }
}

/// The GPU bytes a chunk holds with levels down to `resident`.
pub(crate) fn resident_bytes(chunk: &LodChunk, resident: usize) -> u64 {
    let level = chunk.levels[resident];
    let per_vertex = 32 + 16 + if chunk.colors.is_some() { 4 } else { 0 };
    u64::from(level.vertex_count) * per_vertex
        + u64::from(level.first_index + level.index_count) * 4
}

struct Want {
    mesh: usize,
    chunk: usize,
    pixels: f32,
    wanted: usize,
    resident: usize,
}

/// Bring the chunks of each streamed mesh in `meshes` (from
/// [`LodMesh::upload_streaming`]), drawn at `models[i]`, toward the levels
/// `view` needs, within `budget`. Call it once a frame before drawing; meshes
/// uploaded otherwise are left alone.
pub fn stream(
    device: &wgpu::Device,
    meshes: &mut [MeshBuffer],
    models: &[Vec<Mat4>],
    view: &LodView,
    budget: &StreamBudget,
) -> StreamStats {
    let mut wants = Vec::new();
    let mut used = 0_u64;
    for (m, (buffer, models)) in meshes.iter().zip(models).enumerate() {
        let Some(source) = &buffer.source else {
            continue;
        };
        for (c, (gpu, cpu)) in buffer.chunks.iter().zip(source.chunks()).enumerate() {
            let Some(lod) = gpu.lod() else { continue };
            let (min, max) = gpu.bounds();
            let pixels = chunk_pixels(view, min, max, models, true).unwrap_or(0.0);
            let (wanted, _) = pick(&cpu.levels, pixels * PREFETCH, view.error_budget());
            used += resident_bytes(cpu, lod.resident);
            wants.push(Want {
                mesh: m,
                chunk: c,
                pixels,
                wanted,
                resident: lod.resident,
            });
        }
    }
    let chunk_of = |w: &Want| -> &LodChunk {
        let source = meshes[w.mesh].source.as_ref().expect("streamed");
        &source.chunks()[w.chunk]
    };

    // Detail beyond what the view wants, least on screen first, is what
    // goes when the budget is full.
    let mut spare: Vec<&Want> = wants.iter().filter(|w| w.resident < w.wanted).collect();
    spare.sort_by(|a, b| b.pixels.total_cmp(&a.pixels));
    let mut refine: Vec<&Want> = wants.iter().filter(|w| w.wanted < w.resident).collect();
    refine.sort_by(|a, b| b.pixels.total_cmp(&a.pixels));

    let mut changes = Vec::new();
    let mut uploaded = 0_u64;
    let mut pending = refine.len();
    for w in refine {
        let chunk = chunk_of(w);
        let have = resident_bytes(chunk, w.resident);
        // The finest level up to the wanted one that fits once spare
        // detail on chunks smaller on screen is dropped.
        let mut level = w.wanted;
        let fits = |level: usize, used: u64| {
            used - have + resident_bytes(chunk, level) <= budget.resident_bytes
        };
        while !fits(level, used) {
            match spare.last() {
                Some(s) if s.pixels < w.pixels => {
                    let s = spare.pop().expect("checked");
                    let from = resident_bytes(chunk_of(s), s.resident);
                    let to = resident_bytes(chunk_of(s), s.wanted);
                    used = used - from + to;
                    uploaded += to;
                    changes.push((s.mesh, s.chunk, s.wanted));
                }
                _ => break,
            }
        }
        while level < w.resident && !fits(level, used) {
            level += 1;
        }
        if level == w.resident {
            continue;
        }
        let cost = resident_bytes(chunk, level);
        if uploaded > 0 && uploaded + cost > budget.upload_bytes {
            break;
        }
        used = used - have + cost;
        uploaded += cost;
        changes.push((w.mesh, w.chunk, level));
        if level == w.wanted {
            pending -= 1;
        }
    }

    for (m, c, level) in changes {
        let buffer = &mut meshes[m];
        let source = buffer.source.as_ref().expect("streamed");
        let chunk = &source.chunks()[c];
        buffer.chunks[c] = upload_prefix(device, &source.label, chunk, level);
    }
    StreamStats {
        resident_bytes: used,
        uploaded_bytes: uploaded,
        pending,
        chunks: wants.len(),
    }
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
