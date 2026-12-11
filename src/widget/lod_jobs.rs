//! Large meshes, built off the UI thread: a coarse preview first, then
//! levels of detail streamed to the GPU as the view needs them.

use super::types::MeshDrawGroup;
#[cfg(feature = "lod")]
use crate::mesh::Mesh;
use crate::mesh::MeshBuffer;
use iced::wgpu;

/// Meshes with at least this many triangles get levels of detail.
#[cfg(feature = "lod")]
pub(crate) const LOD_MIN_TRIANGLES: usize = 1 << 17;

/// Triangles in the preview drawn while the levels are built.
#[cfg(feature = "lod")]
const PREVIEW_TRIANGLES: usize = 1 << 17;

/// What a worker has finished for one mesh.
#[cfg(feature = "lod")]
#[derive(Default)]
struct Ready {
    preview: Option<Mesh>,
    lod: Option<crate::mesh::LodMesh>,
}

#[cfg(feature = "lod")]
type Slot = std::sync::Arc<parking_lot::Mutex<Ready>>;

/// The builds in flight, one slot per draw group, and the budget the
/// streamed meshes share.
#[derive(Default)]
pub(crate) struct LodJobs {
    #[cfg(feature = "lod")]
    pending: Vec<Option<Slot>>,
    #[cfg(feature = "lod")]
    budget: crate::mesh::StreamBudget,
}

impl LodJobs {
    /// Upload the meshes of `draws`: small ones in full, large ones as an
    /// empty stand-in while a worker builds their preview and levels.
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        draws: &[MeshDrawGroup],
    ) -> Vec<MeshBuffer> {
        #[cfg(feature = "lod")]
        {
            self.pending = draws.iter().map(|group| start(&group.mesh)).collect();
            draws
                .iter()
                .zip(&self.pending)
                .map(|(group, slot)| match slot {
                    Some(_) => Mesh::custom(Vec::new(), group.mesh.label())
                        .upload(device)
                        .with_fingerprint(group.mesh.fingerprint()),
                    None => group.mesh.upload(device),
                })
                .collect()
        }
        #[cfg(not(feature = "lod"))]
        draws.iter().map(|d| d.mesh.upload(device)).collect()
    }

    /// Swap in what the workers finished, then stream the levels the view
    /// needs. `models` are each group's instance transforms.
    #[cfg_attr(not(feature = "lod"), allow(unused_variables))]
    pub(crate) fn update(
        &mut self,
        device: &wgpu::Device,
        buffers: &mut [MeshBuffer],
        models: &[Vec<glam::Mat4>],
        view: &crate::pipeline::lod::LodView,
    ) -> super::refining::Refining {
        #[cfg(feature = "lod")]
        {
            let mut streamed = false;
            for (slot, buffer) in self.pending.iter_mut().zip(buffers.iter_mut()) {
                let Some(ready) = slot else { continue };
                streamed = true;
                let mut ready = ready.lock();
                let fingerprint = buffer.fingerprint();
                if let Some(lod) = ready.lod.take() {
                    *buffer = lod.upload_streaming(device);
                    drop(ready);
                    *slot = None;
                } else if let Some(preview) = ready.preview.take() {
                    *buffer = preview.upload(device).with_fingerprint(fingerprint);
                }
            }
            let building = self.pending.iter().filter(|s| s.is_some()).count();
            if !streamed && !buffers.iter().any(MeshBuffer::is_streamed) {
                return super::refining::Refining::default();
            }
            let stats = crate::mesh::stream(device, buffers, models, view, &self.budget);
            super::refining::Refining::new(building, stats.pending, stats.chunks)
        }
        #[cfg(not(feature = "lod"))]
        super::refining::Refining::default()
    }
}

/// Start the preview and levels of `mesh` on a worker when it is large.
#[cfg(feature = "lod")]
fn start(mesh: &Mesh) -> Option<Slot> {
    if mesh.triangle_count() < LOD_MIN_TRIANGLES {
        return None;
    }
    let mesh = mesh.clone();
    let slot = Slot::default();
    let ready = slot.clone();
    // A build for a mesh replaced meanwhile fills a slot no one reads.
    std::thread::Builder::new()
        .name("ic3d-lod".into())
        .spawn(move || {
            ready.lock().preview = Some(mesh.preview(PREVIEW_TRIANGLES));
            let lod = mesh.lod();
            ready.lock().lod = Some(lod);
        })
        .ok()?;
    Some(slot)
}
