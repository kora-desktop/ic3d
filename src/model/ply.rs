//! Stanford PLY, ASCII or binary: the `vertex` and `face` elements.

use super::{indexed, Format, LoadError, Model, ModelMaterial, ModelPart};
use ply_rs_bw::parser::Parser;
use ply_rs_bw::ply::{DefaultElement, Property};

pub(super) fn read(bytes: &[u8]) -> Result<Model, LoadError> {
    let mut cursor = std::io::Cursor::new(bytes);
    let ply = Parser::<DefaultElement>::new()
        .read_ply(&mut cursor)
        .map_err(|e| LoadError::Parse(e.to_string()))?;
    let vertices = ply
        .payload
        .get("vertex")
        .ok_or_else(|| LoadError::Parse("no vertex element".into()))?;
    let scalar = |v: &DefaultElement, key: &str| v.get(key).and_then(Property::to_f32_lossy);
    let mut positions = Vec::with_capacity(vertices.len());
    let mut normals = Vec::with_capacity(vertices.len());
    let mut color = [0.0_f64; 3];
    let mut colored = 0_usize;
    for v in vertices {
        positions.push([
            scalar(v, "x").unwrap_or(0.0),
            scalar(v, "y").unwrap_or(0.0),
            scalar(v, "z").unwrap_or(0.0),
        ]);
        if let (Some(x), Some(y), Some(z)) = (scalar(v, "nx"), scalar(v, "ny"), scalar(v, "nz")) {
            normals.push([x, y, z]);
        }
        if let (Some(r), Some(g), Some(b)) = (
            channel(v.get("red")),
            channel(v.get("green")),
            channel(v.get("blue")),
        ) {
            color[0] += f64::from(r);
            color[1] += f64::from(g);
            color[2] += f64::from(b);
            colored += 1;
        }
    }
    let mut indices = Vec::new();
    for face in ply.payload.get("face").map_or(&[][..], Vec::as_slice) {
        let list = face
            .get("vertex_indices")
            .or_else(|| face.get("vertex_index"))
            .map(list_u32)
            .unwrap_or_default();
        // A polygon is a fan around its first corner.
        for i in 1..list.len().saturating_sub(1) {
            indices.extend_from_slice(&[list[0], list[i], list[i + 1]]);
        }
    }
    if indices.is_empty() {
        return Err(LoadError::Empty);
    }
    let normals = (normals.len() == positions.len()).then_some(normals.as_slice());
    let mesh = indexed::mesh("ply", &positions, normals, None, &indices);
    // Vertex colours are not drawn one by one; their average colours the model.
    let (materials, material) = if colored > 0 {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let avg = color.map(|c| (c / colored as f64) as f32);
        let to_linear = |c: f32| c.powf(2.2);
        let base = [to_linear(avg[0]), to_linear(avg[1]), to_linear(avg[2]), 1.0];
        (vec![ModelMaterial::new("vertex colours", base)], Some(0))
    } else {
        (Vec::new(), None)
    };
    let part = ModelPart::new(mesh, material, None, positions.len());
    Ok(Model::new(
        Format::Ply,
        vec![part],
        Vec::new(),
        materials,
        Vec::new(),
    ))
}

/// A colour channel as 0 to 1: bytes are 0 to 255, floats already 0 to 1.
fn channel(p: Option<&Property>) -> Option<f32> {
    match p? {
        Property::UChar(v) => Some(f32::from(*v) / 255.0),
        Property::Float(v) => Some(v.clamp(0.0, 1.0)),
        Property::Double(v) =>
        {
            #[allow(clippy::cast_possible_truncation)]
            Some(v.clamp(0.0, 1.0) as f32)
        }
        _ => None,
    }
}

fn list_u32(p: &Property) -> Vec<u32> {
    let signed = |v: i64| u32::try_from(v).unwrap_or(u32::MAX);
    match p {
        Property::ListChar(v) => v.iter().map(|&i| signed(i64::from(i))).collect(),
        Property::ListUChar(v) => v.iter().map(|&i| u32::from(i)).collect(),
        Property::ListShort(v) => v.iter().map(|&i| signed(i64::from(i))).collect(),
        Property::ListUShort(v) => v.iter().map(|&i| u32::from(i)).collect(),
        Property::ListInt(v) => v.iter().map(|&i| signed(i64::from(i))).collect(),
        Property::ListUInt(v) => v.clone(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
#[path = "ply_tests.rs"]
mod tests;
