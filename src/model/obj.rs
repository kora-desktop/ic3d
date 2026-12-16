//! Wavefront OBJ, with materials and diffuse textures from the MTL files it
//! names, and vertex colours (`v x y z r g b`).

use super::{
    indexed, AlphaMode, Format, LoadError, Model, ModelImage, ModelMaterial, ModelPart,
    ModelTexture,
};
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

pub(super) fn read(bytes: &[u8], base: Option<&Path>) -> Result<Model, LoadError> {
    let mut reader = std::io::BufReader::new(bytes);
    // Triangles with one index for every attribute, points and lines left out.
    let options = tobj::GPU_LOAD_OPTIONS;
    let missing = RefCell::new(Vec::new());
    let (models, materials) = tobj::load_obj_buf(&mut reader, &options, |name| {
        // A missing MTL leaves the model grey rather than failing it.
        let read = match base {
            Some(dir) => tobj::load_mtl(dir.join(name)),
            None => Err(tobj::LoadError::OpenFileFailed),
        };
        if matches!(read, Err(tobj::LoadError::OpenFileFailed)) {
            missing.borrow_mut().push(name.display().to_string());
        }
        read
    })
    .map_err(|e| LoadError::Parse(e.to_string()))?;
    let mut images: Vec<ModelImage> = Vec::new();
    let mut missing_texture = false;
    let materials: Vec<ModelMaterial> = materials
        .unwrap_or_default()
        .into_iter()
        .map(|m| {
            let texture = m.diffuse_texture.as_deref().and_then(|name| {
                // The options before the name (`-s 1 1 1 a.png`) are skipped.
                let file = name.split_whitespace().last()?.replace('\\', "/");
                let bytes = base.and_then(|dir| std::fs::read(dir.join(&file)).ok());
                if bytes.is_none() {
                    missing.borrow_mut().push(file);
                }
                let image = bytes.and_then(|b| ModelImage::decode(&b));
                missing_texture |= image.is_none();
                let image = image?;
                images.push(image);
                Some(images.len() - 1)
            });
            let [r, g, b] = m.diffuse.unwrap_or([0.8, 0.8, 0.8]);
            let alpha = m.dissolve.unwrap_or(1.0);
            // Phong exponents run to about 1000; map them onto roughness.
            let roughness = 1.0
                - (m.shininess.unwrap_or(32.0) / 1000.0)
                    .clamp(0.0, 1.0)
                    .sqrt();
            let mut material =
                ModelMaterial::new(m.name, [r, g, b, alpha]).with_finish(0.0, roughness);
            if alpha < 1.0 {
                material = material.with_alpha_mode(AlphaMode::Blend);
            }
            match texture {
                // OBJ's V runs up the picture; images run down.
                Some(i) => material.with_base_color_texture(
                    ModelTexture::new(i, 0).with_transform([0.0, 1.0], 0.0, [1.0, -1.0]),
                    images[i].average(),
                ),
                None => material,
            }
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
            let mut part = ModelPart::new(triangles, material, None, positions.len());
            if uvs.len() == positions.len() {
                part = part.with_texcoords(vec![Arc::from(indexed::flatten(
                    &uvs,
                    &mesh.indices,
                    positions.len(),
                ))]);
            }
            let colors: Vec<[f32; 4]> = mesh
                .vertex_color
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]].map(super::picture::srgb_to_linear))
                .map(|[r, g, b]| [r, g, b, 1.0])
                .collect();
            if colors.len() == positions.len() {
                part = part.with_colors(indexed::flatten(&colors, &mesh.indices, positions.len()));
            }
            part
        })
        .collect();
    let unsupported = if missing_texture {
        vec!["some textures".to_string()]
    } else {
        Vec::new()
    };
    Ok(
        Model::new(Format::Obj, parts, Vec::new(), materials, Vec::new())
            .with_images(images)
            .with_unsupported(unsupported)
            .with_missing(missing.into_inner()),
    )
}

#[cfg(test)]
#[path = "obj_tests.rs"]
mod tests;
