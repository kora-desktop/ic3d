//! STL, ASCII or binary: one mesh, no materials, with the facet colours a
//! binary file may keep in its attribute bytes (VisCAM and Magics styles).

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
    let mut part = ModelPart::new(mesh, None, None, positions.len());
    if let Some(colors) = facet_colors(bytes, stl.faces.len()) {
        part = part.with_colors(colors.iter().flat_map(|c| [*c; 3]).collect());
    }
    Ok(Model::new(
        Format::Stl,
        vec![part],
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ))
}

/// Each facet's linear colour from a binary file's attribute bytes, when any
/// facet has one. Magics files say `COLOR=` in the header and mark a facet's
/// own colour with bit 15 clear; VisCAM and SolidView mark it with bit 15 set.
fn facet_colors(bytes: &[u8], faces: usize) -> Option<Vec<[f32; 4]>> {
    if bytes.len() != 84 + 50 * faces || faces == 0 {
        return None;
    }
    let magics = bytes[..80].windows(6).any(|w| w == b"COLOR=");
    let default = if magics {
        let at = bytes[..80].windows(6).position(|w| w == b"COLOR=")? + 6;
        let c = bytes.get(at..at + 4)?;
        [c[0], c[1], c[2], c[3]].map(|v| f32::from(v) / 255.0)
    } else {
        [0.8, 0.8, 0.8, 1.0]
    };
    let mut any = false;
    let colors = (0..faces)
        .map(|i| {
            let at = 84 + 50 * i + 48;
            let attr = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
            let own = if magics {
                attr & 0x8000 == 0
            } else {
                attr & 0x8000 != 0
            };
            if !own || (magics && attr == 0) {
                return linear(default);
            }
            any = true;
            let five = |shift: u16| f32::from((attr >> shift) & 31) / 31.0;
            let (r, g, b) = if magics {
                (five(0), five(5), five(10))
            } else {
                (five(10), five(5), five(0))
            };
            linear([r, g, b, 1.0])
        })
        .collect();
    any.then_some(colors)
}

fn linear(c: [f32; 4]) -> [f32; 4] {
    use super::picture::srgb_to_linear;
    [
        srgb_to_linear(c[0]),
        srgb_to_linear(c[1]),
        srgb_to_linear(c[2]),
        c[3],
    ]
}

#[cfg(test)]
#[path = "stl_tests.rs"]
mod tests;
