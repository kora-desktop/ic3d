//! STL, ASCII or binary: one mesh, no materials.

use super::{indexed, Format, LoadError, Model, ModelPart};

pub(super) fn read(bytes: &[u8]) -> Result<Model, LoadError> {
    let mut cursor = std::io::Cursor::new(bytes);
    let stl = stl_io::read_stl(&mut cursor).map_err(|e| LoadError::Parse(e.to_string()))?;
    let positions: Vec<[f32; 3]> = stl.vertices.iter().map(|v| v.0).collect();
    let indices: Vec<u32> = stl
        .faces
        .iter()
        .flat_map(|f| f.vertices.map(|i| u32::try_from(i).unwrap_or(u32::MAX)))
        .collect();
    // STL's own facet normals are often zero or wrong; the face's own is used.
    let mesh = indexed::mesh("stl", &positions, None, None, &indices);
    let part = ModelPart::new(mesh, None, None, positions.len());
    Ok(Model::new(
        Format::Stl,
        vec![part],
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ))
}

#[cfg(test)]
#[path = "stl_tests.rs"]
mod tests;
