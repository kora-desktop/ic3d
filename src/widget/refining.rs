//! How far a scene's large meshes are from the detail the view needs.

use crate::mesh::Mesh;
use parking_lot::Mutex;
use std::sync::Arc;

/// The work left before a [`scene_3d`](super::scene_3d) draws its large
/// meshes at the detail the view needs: meshes whose levels are still being
/// built, and streamed chunks still coarser than the view wants.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Refining {
    building: usize,
    pending: usize,
    chunks: usize,
}

impl Refining {
    pub(crate) fn new(building: usize, pending: usize, chunks: usize) -> Self {
        Self {
            building,
            pending,
            chunks,
        }
    }

    /// Meshes whose levels are still being built; they draw a preview.
    #[must_use]
    pub fn building(&self) -> usize {
        self.building
    }

    /// Streamed chunks still coarser than the view wants.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.pending
    }

    /// Every streamed chunk, pending or not.
    #[must_use]
    pub fn chunks(&self) -> usize {
        self.chunks
    }

    /// Whether everything is drawn at the detail the view needs.
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.building == 0 && self.pending == 0
    }

    /// The share of the work done, 0 to 1: 0 while levels are being built,
    /// then the share of chunks at the detail the view wants.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn progress(&self) -> f32 {
        if self.is_done() {
            return 1.0;
        }
        if self.building > 0 || self.chunks == 0 {
            return 0.0;
        }
        1.0 - self.pending.min(self.chunks) as f32 / self.chunks as f32
    }
}

/// Whether a [`scene_3d`](super::scene_3d) refines `mesh`: draws a preview
/// first, builds its levels off the window's thread and streams them in.
#[must_use]
pub fn refines(mesh: &Mesh) -> bool {
    #[cfg(feature = "lod")]
    return mesh.triangle_count() >= super::lod_jobs::LOD_MIN_TRIANGLES;
    #[cfg(not(feature = "lod"))]
    {
        let _ = mesh;
        false
    }
}

/// The last [`Refining`] a frame's prepare found, and a count of prepares,
/// shared between the widget and its primitive.
pub(crate) type RefineCell = Arc<Mutex<(u64, Refining)>>;

#[cfg(test)]
#[path = "refining_tests.rs"]
mod tests;
