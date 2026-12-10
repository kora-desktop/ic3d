//! Wavefront OBJ, with materials from the MTL files it names.

use super::{indexed, Format, LoadError, Model, ModelMaterial, ModelPart};
use std::path::Path;

pub(super) fn read(bytes: &[u8], base: Option<&Path>) -> Result<Model, LoadError> {
    let mut reader = std::io::BufReader::new(bytes);
    // Triangles with one index for every attribute, points and lines left out.
    let options = tobj::GPU_LOAD_OPTIONS;
    let (models, materials) = tobj::load_obj_buf(&mut reader, &options, |name| {
        // A missing MTL leaves the model grey rather than failing it.
        let Some(dir) = base else {
            return Err(tobj::LoadError::OpenFileFailed);
        };
        tobj::load_mtl(dir.join(name))
    })
    .map_err(|e| LoadError::Parse(e.to_string()))?;
    let materials: Vec<ModelMaterial> = materials
        .unwrap_or_default()
        .into_iter()
        .map(|m| {
            let [r, g, b] = m.diffuse.unwrap_or([0.8, 0.8, 0.8]);
            let alpha = m.dissolve.unwrap_or(1.0);
            // Phong exponents run to about 1000; map them onto roughness.
            let roughness = 1.0
                - (m.shininess.unwrap_or(32.0) / 1000.0)
                    .clamp(0.0, 1.0)
                    .sqrt();
            ModelMaterial::new(m.name, [r, g, b, alpha]).with_finish(0.0, roughness)
        })
        .collect();
    let parts = models
        .into_iter()
        .map(|m| {
            let mesh = &m.mesh;
            let positions: Vec<[f32; 3]> = mesh
                .positions
                .chunks_exact(3)
                .map(|p| [p[0], p[1], p[2]])
                .collect();
            let normals: Vec<[f32; 3]> = mesh
                .normals
                .chunks_exact(3)
                .map(|n| [n[0], n[1], n[2]])
                .collect();
            let uvs: Vec<[f32; 2]> = mesh
                .texcoords
                .chunks_exact(2)
                .map(|t| [t[0], t[1]])
                .collect();
            let triangles = indexed::mesh(
                &m.name,
                &positions,
                Some(&normals),
                Some(&uvs),
                &mesh.indices,
            );
            let material = mesh.material_id.filter(|&i| i < materials.len());
            ModelPart::new(triangles, material, None, positions.len())
        })
        .collect();
    Ok(Model::new(
        Format::Obj,
        parts,
        Vec::new(),
        materials,
        Vec::new(),
    ))
}

#[cfg(test)]
#[path = "obj_tests.rs"]
mod tests;
