//! Binary PLY read straight into flat lists, one pass over the bytes. A scan
//! of tens of millions of triangles needs about the size of the result, not a
//! map per vertex and per face.

use super::LoadError;

/// What a PLY file holds that a model uses.
#[derive(Debug, Default)]
pub(super) struct Raw {
    pub positions: Vec<[f32; 3]>,
    /// One per vertex when every vertex has one, else empty.
    pub normals: Vec<[f32; 3]>,
    /// sRGB colour channels, 0 to 1, with alpha; one per vertex or empty.
    pub colors: Vec<[f32; 4]>,
    /// Triangles, polygons fanned around their first corner.
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

#[derive(Debug)]
enum Property {
    Scalar(String, Scalar),
    List(String, Scalar, Scalar),
}

#[derive(Debug)]
struct Element {
    name: String,
    count: usize,
    properties: Vec<Property>,
}

/// The header: whether the body is big-endian, its elements, and where the body starts.
#[derive(Debug)]
struct Header {
    big_endian: bool,
    elements: Vec<Element>,
    body: usize,
}

/// Whether `bytes` is a binary PLY file this reader takes.
pub(super) fn is_binary(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(256)];
    let text = String::from_utf8_lossy(head);
    text.lines()
        .find(|l| l.starts_with("format"))
        .is_some_and(|l| l.contains("binary_"))
}

fn header(bytes: &[u8]) -> Result<Header, LoadError> {
    let bad = |why: &str| LoadError::Parse(format!("PLY header: {why}"));
    let end = bytes
        .windows(10)
        .position(|w| w == b"end_header")
        .ok_or_else(|| bad("no end_header"))?;
    let mut body = end + 10;
    // The line ends in \n or \r\n.
    if bytes.get(body) == Some(&b'\r') {
        body += 1;
    }
    if bytes.get(body) == Some(&b'\n') {
        body += 1;
    }
    let text = String::from_utf8_lossy(&bytes[..end]);
    let mut big_endian = false;
    let mut elements: Vec<Element> = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["format", "binary_big_endian", ..] => big_endian = true,
            ["format", "binary_little_endian", ..] => big_endian = false,
            ["format", ..] => return Err(bad("not binary")),
            ["element", name, count] => elements.push(Element {
                name: (*name).to_string(),
                count: count.parse().map_err(|_| bad("element count"))?,
                properties: Vec::new(),
            }),
            ["property", "list", count, item, name] => {
                let element = elements
                    .last_mut()
                    .ok_or_else(|| bad("property before element"))?;
                let count = Scalar::parse(count).ok_or_else(|| bad("list count type"))?;
                let item = Scalar::parse(item).ok_or_else(|| bad("list item type"))?;
                element
                    .properties
                    .push(Property::List((*name).to_string(), count, item));
            }
            ["property", kind, name] => {
                let element = elements
                    .last_mut()
                    .ok_or_else(|| bad("property before element"))?;
                let kind = Scalar::parse(kind).ok_or_else(|| bad("property type"))?;
                element
                    .properties
                    .push(Property::Scalar((*name).to_string(), kind));
            }
            _ => {}
        }
    }
    Ok(Header {
        big_endian,
        elements,
        body,
    })
}

/// A cursor over the body.
struct Body<'a> {
    bytes: &'a [u8],
    at: usize,
    big_endian: bool,
}

impl Body<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], LoadError> {
        let end = self.at + N;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| LoadError::Parse("PLY file ends early".into()))?;
        self.at = end;
        let mut out = [0; N];
        out.copy_from_slice(slice);
        if self.big_endian {
            out.reverse();
        }
        Ok(out)
    }

    /// The next value of type `kind`, as f64 (exact for every PLY integer).
    fn value(&mut self, kind: Scalar) -> Result<f64, LoadError> {
        Ok(match kind {
            Scalar::I8 => f64::from(i8::from_le_bytes(self.take()?)),
            Scalar::U8 => f64::from(u8::from_le_bytes(self.take()?)),
            Scalar::I16 => f64::from(i16::from_le_bytes(self.take()?)),
            Scalar::U16 => f64::from(u16::from_le_bytes(self.take()?)),
            Scalar::I32 => f64::from(i32::from_le_bytes(self.take()?)),
            Scalar::U32 => f64::from(u32::from_le_bytes(self.take()?)),
            Scalar::F32 => f64::from(f32::from_le_bytes(self.take()?)),
            Scalar::F64 => f64::from_le_bytes(self.take()?),
        })
    }

    /// The next value as an index: a negative or fractional one is past any end.
    fn index(&mut self, kind: Scalar) -> Result<u32, LoadError> {
        Ok(match kind {
            Scalar::U8 => u32::from(u8::from_le_bytes(self.take()?)),
            Scalar::U16 => u32::from(u16::from_le_bytes(self.take()?)),
            Scalar::U32 => u32::from_le_bytes(self.take()?),
            Scalar::I32 => u32::try_from(i32::from_le_bytes(self.take()?)).unwrap_or(u32::MAX),
            other => {
                let v = self.value(other)?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                if v >= 0.0 && v.fract() == 0.0 && v <= f64::from(u32::MAX) {
                    v as u32
                } else {
                    u32::MAX
                }
            }
        })
    }

    fn skip(&mut self, n: usize) -> Result<(), LoadError> {
        let end = self.at.saturating_add(n);
        if end > self.bytes.len() {
            return Err(LoadError::Parse("PLY file ends early".into()));
        }
        self.at = end;
        Ok(())
    }
}

/// Where a vertex property goes.
#[derive(Clone, Copy)]
enum Slot {
    Position(usize),
    Normal(usize),
    Color(usize),
    Skip,
}

fn slot(name: &str) -> Slot {
    match name {
        "x" => Slot::Position(0),
        "y" => Slot::Position(1),
        "z" => Slot::Position(2),
        "nx" => Slot::Normal(0),
        "ny" => Slot::Normal(1),
        "nz" => Slot::Normal(2),
        "red" | "r" => Slot::Color(0),
        "green" | "g" => Slot::Color(1),
        "blue" | "b" => Slot::Color(2),
        "alpha" | "a" => Slot::Color(3),
        _ => Slot::Skip,
    }
}

/// A colour channel as 0 to 1: bytes are 0 to 255, floats already 0 to 1.
/// Other types are not colours.
fn channel(kind: Scalar, v: f64) -> Option<f32> {
    #[allow(clippy::cast_possible_truncation)]
    match kind {
        Scalar::U8 => Some((v / 255.0) as f32),
        Scalar::F32 | Scalar::F64 => Some(v.clamp(0.0, 1.0) as f32),
        _ => None,
    }
}

/// Read a binary PLY file's vertices, normals, colours and faces.
///
/// # Errors
///
/// When the header is not binary PLY or the body is shorter than it says.
pub(super) fn read(bytes: &[u8]) -> Result<Raw, LoadError> {
    let header = header(bytes)?;
    let mut body = Body {
        bytes,
        at: header.body,
        big_endian: header.big_endian,
    };
    let mut raw = Raw::default();
    // A header can claim more than the file holds; reserve no more than fits.
    let room = bytes.len().saturating_sub(header.body);
    for element in &header.elements {
        match element.name.as_str() {
            "vertex" => vertices(&mut body, element, room, &mut raw)?,
            "face" => faces(&mut body, element, room, &mut raw)?,
            _ => skip(&mut body, element)?,
        }
    }
    Ok(raw)
}

fn vertices(
    body: &mut Body<'_>,
    element: &Element,
    room: usize,
    raw: &mut Raw,
) -> Result<(), LoadError> {
    let slots: Vec<(Slot, &Property)> = element
        .properties
        .iter()
        .map(|p| match p {
            Property::Scalar(name, _) => (slot(name), p),
            Property::List(..) => (Slot::Skip, p),
        })
        .collect();
    let has = |want: fn(Slot) -> bool| slots.iter().any(|(s, _)| want(*s));
    let normals = has(|s| matches!(s, Slot::Normal(_)));
    let colored = slots.iter().any(|(s, p)| {
        matches!(s, Slot::Color(0))
            && matches!(p, Property::Scalar(_, k) if channel(*k, 0.0).is_some())
    });
    let capacity = element.count.min(room);
    raw.positions.reserve(capacity);
    if normals {
        raw.normals.reserve(capacity);
    }
    if colored {
        raw.colors.reserve(capacity);
    }
    for _ in 0..element.count {
        let mut position = [0.0_f32; 3];
        let mut normal = [0.0_f32; 3];
        let mut color = [None, None, None, Some(1.0)];
        for (s, p) in &slots {
            match p {
                Property::Scalar(_, kind) => {
                    let v = body.value(*kind)?;
                    #[allow(clippy::cast_possible_truncation)]
                    match s {
                        Slot::Position(i) => position[*i] = v as f32,
                        Slot::Normal(i) => normal[*i] = v as f32,
                        Slot::Color(i) => color[*i] = channel(*kind, v),
                        Slot::Skip => {}
                    }
                }
                Property::List(_, count, item) => {
                    let n = body.index(*count)? as usize;
                    body.skip(n.saturating_mul(item.size()))?;
                }
            }
        }
        raw.positions.push(position);
        if normals {
            raw.normals.push(normal);
        }
        if colored {
            if let [Some(r), Some(g), Some(b), Some(a)] = color {
                raw.colors.push([r, g, b, a]);
            }
        }
    }
    if raw.colors.len() != raw.positions.len() {
        raw.colors = Vec::new();
    }
    Ok(())
}

fn faces(
    body: &mut Body<'_>,
    element: &Element,
    room: usize,
    raw: &mut Raw,
) -> Result<(), LoadError> {
    raw.indices.reserve(element.count.min(room) * 3);
    let mut corners = Vec::new();
    for _ in 0..element.count {
        for p in &element.properties {
            match p {
                Property::List(name, count, item)
                    if name == "vertex_indices" || name == "vertex_index" =>
                {
                    let n = body.index(*count)? as usize;
                    corners.clear();
                    for _ in 0..n {
                        corners.push(body.index(*item)?);
                    }
                    // A polygon is a fan around its first corner.
                    for i in 1..n.saturating_sub(1) {
                        raw.indices
                            .extend_from_slice(&[corners[0], corners[i], corners[i + 1]]);
                    }
                }
                Property::List(_, count, item) => {
                    let n = body.index(*count)? as usize;
                    body.skip(n.saturating_mul(item.size()))?;
                }
                Property::Scalar(_, kind) => body.skip(kind.size())?,
            }
        }
    }
    Ok(())
}

fn skip(body: &mut Body<'_>, element: &Element) -> Result<(), LoadError> {
    for _ in 0..element.count {
        for p in &element.properties {
            match p {
                Property::Scalar(_, kind) => body.skip(kind.size())?,
                Property::List(_, count, item) => {
                    let n = body.index(*count)? as usize;
                    body.skip(n.saturating_mul(item.size()))?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "ply_binary_tests.rs"]
mod tests;
