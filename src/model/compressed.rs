//! Compressed glTF geometry, decoded before the rest of the reader sees the
//! document: Draco meshes (`KHR_draco_mesh_compression`) and meshopt buffer
//! views (`EXT_meshopt_compression`, `KHR_meshopt_compression`). The decoded
//! bytes become new buffers, and the document is rewritten to read them.

use std::path::Path;

use ::gltf::buffer::Data;
use ::gltf::json::accessor::{ComponentType, GenericComponentType, Type};
use ::gltf::json::validation::{Checked, USize64};
use ::gltf::json::{self, Index, Root, Value};

use super::LoadError;

pub(super) const MESHOPT: [&str; 2] = ["EXT_meshopt_compression", "KHR_meshopt_compression"];
pub(super) const DRACO: &str = "KHR_draco_mesh_compression";

/// The document's buffers, with the meshopt placeholders left empty, and the
/// document rewritten to read decoded copies of every compressed part.
pub(super) fn load(
    document: ::gltf::Document,
    base: Option<&Path>,
    mut blob: Option<Vec<u8>>,
) -> Result<(::gltf::Document, Vec<Data>), LoadError> {
    let mut buffers = Vec::new();
    for buffer in document.buffers() {
        let placeholder = MESHOPT.iter().any(|name| {
            buffer
                .extension_value(name)
                .and_then(|e| e.get("fallback"))
                .and_then(Value::as_bool)
                == Some(true)
        });
        if placeholder {
            buffers.push(Data(Vec::new()));
            continue;
        }
        let data = Data::from_source_and_blob(buffer.source(), base, &mut blob)
            .map_err(|e| unread(&buffer, e))?;
        if data.len() < buffer.length() {
            return Err(LoadError::Parse(format!(
                "buffer {} is shorter than it says",
                buffer.index()
            )));
        }
        buffers.push(data);
    }
    let compressed = document
        .extensions_used()
        .any(|e| e == DRACO || MESHOPT.contains(&e));
    if !compressed {
        return Ok((document, buffers));
    }
    let mut root = document.into_json();
    meshopt_views(&mut root, &mut buffers)?;
    draco_primitives(&mut root, &mut buffers)?;
    Ok((
        ::gltf::Document::from_json_without_validation(root),
        buffers,
    ))
}

/// Why a buffer's bytes are not there: the file it names is missing, could not
/// be read, or the document is wrong.
fn unread(buffer: &::gltf::Buffer, error: ::gltf::Error) -> LoadError {
    let ::gltf::buffer::Source::Uri(uri) = buffer.source() else {
        return LoadError::Parse(error.to_string());
    };
    match error {
        ::gltf::Error::Io(e) if e.kind() != std::io::ErrorKind::NotFound => {
            LoadError::Io(format!("{}: {e}", super::gltf::percent_decode(uri)))
        }
        ::gltf::Error::Io(_) | ::gltf::Error::ExternalReferenceInSliceImport => {
            LoadError::Missing(super::gltf::percent_decode(uri))
        }
        e => LoadError::Parse(e.to_string()),
    }
}

fn broken(what: &str) -> LoadError {
    LoadError::Parse(format!("its {what} could not be decoded"))
}

/// Add `bytes` as a new buffer with one view over it, and return the view.
fn add_view(
    root: &mut Root,
    buffers: &mut Vec<Data>,
    bytes: Vec<u8>,
    stride: Option<usize>,
) -> Index<json::buffer::View> {
    let length = USize64(bytes.len() as u64);
    buffers.push(Data(bytes));
    root.buffers.push(json::Buffer {
        byte_length: length,
        name: None,
        uri: None,
        extensions: None,
        extras: json::Extras::default(),
    });
    root.buffer_views.push(json::buffer::View {
        buffer: Index::new(u32::try_from(root.buffers.len() - 1).unwrap_or(u32::MAX)),
        byte_length: length,
        byte_offset: None,
        byte_stride: stride.map(json::buffer::Stride),
        name: None,
        target: None,
        extensions: None,
        extras: json::Extras::default(),
    });
    Index::new(u32::try_from(root.buffer_views.len() - 1).unwrap_or(u32::MAX))
}

fn meshopt_views(root: &mut Root, buffers: &mut Vec<Data>) -> Result<(), LoadError> {
    for index in 0..root.buffer_views.len() {
        let Some(others) = root.buffer_views[index]
            .extensions
            .as_mut()
            .map(|e| &mut e.others)
        else {
            continue;
        };
        let Some(ext) = MESHOPT.iter().find_map(|name| others.remove(*name)) else {
            continue;
        };
        let number = |key: &str| {
            ext.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };
        let (Some(buffer), Some(length), Some(stride), Some(count)) = (
            number("buffer"),
            number("byteLength"),
            number("byteStride"),
            number("count"),
        ) else {
            return Err(broken("meshopt data"));
        };
        let offset = number("byteOffset").unwrap_or(0);
        let source = buffers
            .get(buffer)
            .and_then(|b| b.0.get(offset..offset.checked_add(length)?))
            .ok_or_else(|| broken("meshopt data"))?;
        let mode = ext.get("mode").and_then(Value::as_str).unwrap_or("");
        let filter = ext.get("filter").and_then(Value::as_str).unwrap_or("NONE");
        let bytes = meshopt_decode(source, count, stride, mode, filter)
            .ok_or_else(|| broken("meshopt data"))?;
        let length = USize64(bytes.len() as u64);
        buffers.push(Data(bytes));
        root.buffers.push(json::Buffer {
            byte_length: length,
            name: None,
            uri: None,
            extensions: None,
            extras: json::Extras::default(),
        });
        let view = &mut root.buffer_views[index];
        view.buffer = Index::new(u32::try_from(root.buffers.len() - 1).unwrap_or(u32::MAX));
        view.byte_offset = None;
        view.byte_length = length;
    }
    Ok(())
}

/// One meshopt-compressed view, decoded and unfiltered.
pub(super) fn meshopt_decode(
    source: &[u8],
    count: usize,
    stride: usize,
    mode: &str,
    filter: &str,
) -> Option<Vec<u8>> {
    let mut bytes = match (mode, stride) {
        ("ATTRIBUTES", _) => vertices(source, count, stride)?,
        ("TRIANGLES", 2) => to_bytes(
            &meshopt::decode_index_buffer::<u16>(source, count).ok()?,
            u16::to_ne_bytes,
        ),
        ("TRIANGLES", 4) => to_bytes(
            &meshopt::decode_index_buffer::<u32>(source, count).ok()?,
            u32::to_ne_bytes,
        ),
        ("INDICES", 2) => to_bytes(
            &meshopt::decode_index_sequence::<u16>(source, count).ok()?,
            u16::to_ne_bytes,
        ),
        ("INDICES", 4) => to_bytes(
            &meshopt::decode_index_sequence::<u32>(source, count).ok()?,
            u32::to_ne_bytes,
        ),
        _ => return None,
    };
    match (filter, stride) {
        ("NONE", _) => {}
        ("OCTAHEDRAL", 4) => lanes(
            &mut bytes,
            i8::from_ne_bytes,
            i8::to_ne_bytes,
            meshopt::decode_filter_oct,
        ),
        ("OCTAHEDRAL", 8) => lanes(
            &mut bytes,
            i16::from_ne_bytes,
            i16::to_ne_bytes,
            meshopt::decode_filter_oct,
        ),
        ("QUATERNION", 8) => lanes(
            &mut bytes,
            i16::from_ne_bytes,
            i16::to_ne_bytes,
            meshopt::decode_filter_quat,
        ),
        ("COLOR", 4) => lanes(
            &mut bytes,
            u8::from_ne_bytes,
            u8::to_ne_bytes,
            meshopt::decode_filter_color,
        ),
        ("COLOR", 8) => lanes(
            &mut bytes,
            u16::from_ne_bytes,
            u16::to_ne_bytes,
            meshopt::decode_filter_color,
        ),
        ("EXPONENTIAL", s) if s % 4 == 0 => {
            // Each 32-bit word is decoded on its own.
            let mut words: Vec<[u32; 1]> = bytes
                .chunks_exact(4)
                .map(|c| [u32::from_ne_bytes([c[0], c[1], c[2], c[3]])])
                .collect();
            meshopt::decode_filter_exp(&mut words);
            bytes = to_bytes(&words.concat(), u32::to_ne_bytes);
        }
        _ => return None,
    }
    Some(bytes)
}

fn to_bytes<T: Copy, const W: usize>(values: &[T], f: fn(T) -> [u8; W]) -> Vec<u8> {
    values.iter().flat_map(|&v| f(v)).collect()
}

/// Run a four-lane filter over `bytes` read as lanes of `W` bytes each.
fn lanes<C: Copy, const W: usize>(
    bytes: &mut Vec<u8>,
    read: fn([u8; W]) -> C,
    write: fn(C) -> [u8; W],
    filter: fn(&mut [[C; 4]]),
) {
    let mut values: Vec<[C; 4]> = bytes
        .chunks_exact(4 * W)
        .map(|c| std::array::from_fn(|i| read(std::array::from_fn(|b| c[i * W + b]))))
        .collect();
    filter(&mut values);
    *bytes = to_bytes(&values.concat(), write);
}

/// Decode `count` vertices of `stride` bytes; the codec wants the vertex
/// size as a type, so strides are matched in 4-byte steps up to 128.
fn vertices(source: &[u8], count: usize, stride: usize) -> Option<Vec<u8>> {
    macro_rules! words {
        ($($n:literal)*) => {
            match stride {
                $(s if s == 4 * $n => meshopt::decode_vertex_buffer::<[u32; $n]>(source, count)
                    .ok()
                    .map(|v| to_bytes(&v.concat(), u32::to_ne_bytes)),)*
                _ => None,
            }
        };
    }
    words!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
}

fn draco_primitives(root: &mut Root, buffers: &mut Vec<Data>) -> Result<(), LoadError> {
    for m in 0..root.meshes.len() {
        for p in 0..root.meshes[m].primitives.len() {
            let primitive = &mut root.meshes[m].primitives[p];
            let Some(ext) = primitive
                .extensions
                .as_mut()
                .and_then(|e| e.others.remove(DRACO))
            else {
                continue;
            };
            let view = ext
                .get("bufferView")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|v| root.buffer_views.get(v))
                .ok_or_else(|| broken("Draco mesh"))?;
            let start = view.byte_offset.map_or(0, |o| o.0);
            let range = usize::try_from(start)
                .ok()
                .zip(usize::try_from(start + view.byte_length.0).ok());
            let bytes = range
                .and_then(|(a, b)| buffers.get(view.buffer.value())?.0.get(a..b))
                .ok_or_else(|| broken("Draco mesh"))?;
            let mesh = draco_decode(bytes).ok_or_else(|| broken("Draco mesh"))?;
            let points = mesh.num_points();

            let indices: Vec<u32> = mesh.faces().iter().flatten().map(|p| p.0).collect();
            let template = primitive
                .indices
                .or_else(|| primitive.attributes.values().next().copied());
            let count = indices.len();
            let view = add_view(root, buffers, to_bytes(&indices, u32::to_ne_bytes), None);
            if let Some(template) = template
                .and_then(|t| root.accessors.get(t.value()))
                .cloned()
            {
                let accessor = plain(template, view, count, Type::Scalar, ComponentType::U32);
                root.accessors.push(accessor);
                let index = Index::new(u32::try_from(root.accessors.len() - 1).unwrap_or(u32::MAX));
                root.meshes[m].primitives[p].indices = Some(index);
            }

            let ids = ext
                .get("attributes")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let semantics: Vec<_> = root.meshes[m].primitives[p]
                .attributes
                .iter()
                .map(|(s, a)| (s.clone(), *a))
                .collect();
            for (semantic, original) in semantics {
                let Checked::Valid(name) = &semantic else {
                    continue;
                };
                let Some(id) = ids
                    .get(&name.to_string())
                    .and_then(Value::as_u64)
                    .and_then(|i| u32::try_from(i).ok())
                else {
                    continue;
                };
                let Some(template) = root.accessors.get(original.value()).cloned() else {
                    continue;
                };
                let Some(attribute) = mesh.attribute_by_unique_id(id) else {
                    return Err(broken("Draco mesh"));
                };
                let Checked::Valid(kind) = template.type_ else {
                    continue;
                };
                let width = kind.multiplicity();
                let scale = match (template.normalized, &template.component_type) {
                    (true, Checked::Valid(GenericComponentType(c))) => match c {
                        ComponentType::I8 => 127.0,
                        ComponentType::U8 => 255.0,
                        ComponentType::I16 => 32767.0,
                        ComponentType::U16 => 65535.0,
                        _ => 1.0,
                    },
                    _ => 1.0,
                };
                let values: Vec<f32> = attribute
                    .read_f32s(points, width)
                    .into_iter()
                    .map(|v| {
                        if scale > 1.0 {
                            (v / scale).max(-1.0)
                        } else {
                            v
                        }
                    })
                    .collect();
                let view = add_view(root, buffers, to_bytes(&values, f32::to_ne_bytes), None);
                let accessor = plain(template, view, points, kind, ComponentType::F32);
                root.accessors.push(accessor);
                let index = Index::new(u32::try_from(root.accessors.len() - 1).unwrap_or(u32::MAX));
                root.meshes[m].primitives[p]
                    .attributes
                    .insert(semantic, index);
            }
        }
    }
    Ok(())
}

/// A tightly packed copy of `template` reading `view`.
fn plain(
    mut template: json::Accessor,
    view: Index<json::buffer::View>,
    count: usize,
    kind: Type,
    component: ComponentType,
) -> json::Accessor {
    template.buffer_view = Some(view);
    template.byte_offset = None;
    template.count = USize64(count as u64);
    template.type_ = Checked::Valid(kind);
    template.component_type = Checked::Valid(GenericComponentType(component));
    template.normalized = false;
    template.sparse = None;
    if kind == Type::Scalar && component == ComponentType::U32 {
        template.min = None;
        template.max = None;
    }
    template
}

pub(super) fn draco_decode(bytes: &[u8]) -> Option<draco_core::Mesh> {
    let mut buffer = draco_core::DecoderBuffer::new(bytes);
    let mut mesh = draco_core::Mesh::new();
    draco_core::MeshDecoder::new()
        .decode(&mut buffer, &mut mesh)
        .ok()?;
    Some(mesh)
}

#[cfg(test)]
#[path = "compressed_tests.rs"]
mod tests;
