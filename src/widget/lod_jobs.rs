//! Building large meshes' levels of detail on worker threads after the full
//! mesh is first drawn, and swapping them in when ready.

use super::types::MeshDrawGroup;
use crate::mesh::MeshBuffer;
use iced::wgpu;

/// Meshes with at least this many triangles get levels of detail.
#[cfg(feature = "lod")]
pub(crate) const LOD_MIN_TRIANGLES: usize = 1 << 17;

/// The level builds in flight, one slot per draw group.
#[derive(Default)]
pub(crate) struct LodJobs {
    #[cfg(feature = "lod")]
    pending: Vec<Option<std::sync::mpsc::Receiver<crate::mesh::LodMesh>>>,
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
                    let (send, receive) = std::sync::mpsc::channel();
                    std::thread::Builder::new()
                        .name("ic3d-lod".into())
                        .spawn(move || {
                            // The receiver is gone when the mesh changed meanwhile.
                            let _ = send.send(mesh.lod());
                        })
                        .ok()?;
                    Some(receive)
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
            let Some(receive) = slot else { continue };
            match receive.try_recv() {
                Ok(lod) => {
                    *buffer = lod.upload(device);
                    *slot = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => *slot = None,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        #[cfg(not(feature = "lod"))]
        let _ = (device, buffers);
    }
}
