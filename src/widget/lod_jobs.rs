//! Building large meshes' levels of detail on worker threads after the full
//! mesh is first drawn, and swapping them in when ready.

use super::types::MeshDrawGroup;
use crate::mesh::MeshBuffer;
use iced::wgpu;

/// Meshes with at least this many triangles get levels of detail.
#[cfg(feature = "lod")]
pub(crate) const LOD_MIN_TRIANGLES: usize = 1 << 17;

/// Where a worker leaves the levels it built.
#[cfg(feature = "lod")]
type Ready = std::sync::Arc<parking_lot::Mutex<Option<crate::mesh::LodMesh>>>;

/// The level builds in flight, one slot per draw group.
#[derive(Default)]
pub(crate) struct LodJobs {
    #[cfg(feature = "lod")]
    pending: Vec<Option<Ready>>,
}

impl LodJobs {
    /// Start building levels for each large mesh in `draws`, which were just
    /// uploaded in full; builds for earlier meshes are dropped.
    pub(crate) fn start(&mut self, draws: &[MeshDrawGroup]) {
        #[cfg(feature = "lod")]
        {
            self.pending = draws
                .iter()
                .map(|group| {
                    if group.mesh.triangle_count() < LOD_MIN_TRIANGLES {
                        return None;
                    }
                    let mesh = group.mesh.clone();
                    let ready = Ready::default();
                    let slot = ready.clone();
                    // A build for a mesh replaced meanwhile fills a slot no
                    // one reads.
                    std::thread::Builder::new()
                        .name("ic3d-lod".into())
                        .spawn(move || *slot.lock() = Some(mesh.lod()))
                        .ok()?;
                    Some(ready)
                })
                .collect();
        }
        #[cfg(not(feature = "lod"))]
        let _ = draws;
    }

    /// Upload the levels that are ready in place of their full meshes.
    pub(crate) fn finish(&mut self, device: &wgpu::Device, buffers: &mut [MeshBuffer]) {
        #[cfg(feature = "lod")]
        for (slot, buffer) in self.pending.iter_mut().zip(buffers) {
            let Some(ready) = slot else { continue };
            let Some(lod) = ready.lock().take() else {
                continue;
            };
            *buffer = lod.upload(device);
            *slot = None;
        }
        #[cfg(not(feature = "lod"))]
        let _ = (device, buffers);
    }
}
