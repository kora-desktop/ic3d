//! Stanford PLY, ASCII or binary: the `vertex` and `face` elements, with
//! vertex colours. A file of points alone shows each as a small solid.

use super::picture::srgb_to_linear;
use super::ply_binary::{self, Raw};
use super::{indexed, Format, LoadError, Model, ModelMaterial, ModelPart};
use ply_rs_bw::parser::Parser;
use ply_rs_bw::ply::{DefaultElement, Property};

pub(super) fn read(bytes: &[u8]) -> Result<Model, LoadError> {
    let raw = if ply_binary::is_binary(bytes) {
        ply_binary::read(bytes)?
    } else {
        ascii(bytes)?
    };
    build(raw)
}

/// An ASCII file, through a general PLY parser.
fn ascii(bytes: &[u8]) -> Result<Raw, LoadError> {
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
    let mut colors = Vec::with_capacity(vertices.len());
    for v in vertices {
        positions.push([
            scalar(v, "x").unwrap_or(0.0),
            scalar(v, "y").unwrap_or(0.0),
            scalar(v, "z").unwrap_or(0.0),
        ]);
        if let (Some(x), Some(y), Some(z)) = (scalar(v, "nx"), scalar(v, "ny"), scalar(v, "nz")) {
            normals.push([x, y, z]);
        }
        let get = |a: &str, b: &str| channel(v.get(a).or_else(|| v.get(b)));
        if let (Some(r), Some(g), Some(b)) = (get("red", "r"), get("green", "g"), get("blue", "b"))
        {
            let a = get("alpha", "a").unwrap_or(1.0);
            colors.push([r, g, b, a]);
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
    Ok(Raw {
        positions,
        normals,
        colors,
        indices,
    })
}

/// The model of what a file held.
fn build(raw: Raw) -> Result<Model, LoadError> {
    let Raw {
        positions,
        normals,
        mut colors,
        indices,
    } = raw;
    for c in &mut colors {
        *c = [
            srgb_to_linear(c[0]),
            srgb_to_linear(c[1]),
            srgb_to_linear(c[2]),
            c[3],
        ];
    }
    let colored = !colors.is_empty() && colors.len() == positions.len();
    if indices.is_empty() {
        let listed = indexed::sequence(positions.len());
        let mut part = ModelPart::new(
            indexed::points("ply", &positions, &listed),
            None,
            None,
            positions.len(),
        );
        if colored {
            part = part.with_colors(indexed::spread_points(&colors, &listed, &positions));
        }
        return Ok(Model::new(
            Format::Ply,
            vec![part],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ));
    }
    let normals = (normals.len() == positions.len()).then_some(normals.as_slice());
    let mesh = indexed::mesh("ply", &positions, normals, None, &indices);
    // A drawer of one colour per part shows the vertex colours' average.
    let (materials, material) = if colored {
        let mut sum = [0.0_f64; 4];
        for c in &colors {
            for (s, v) in sum.iter_mut().zip(c) {
                *s += f64::from(*v);
            }
        }
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let avg = sum.map(|s| (s / colors.len() as f64) as f32);
        let material = ModelMaterial::new("vertex colours", [1.0; 4]).with_flat_color(avg);
        (vec![material], Some(0))
    } else {
        (Vec::new(), None)
    };
    let mut part = ModelPart::new(mesh, material, None, positions.len());
    if colored {
        part = part.with_colors(indexed::flatten(&colors, &indices, positions.len()));
    }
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
