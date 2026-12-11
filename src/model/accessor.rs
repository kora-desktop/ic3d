//! Reading a glTF accessor as floats, whatever its component type: quantized
//! (`KHR_mesh_quantization`), normalized, strided, sparse or without a buffer.

use ::gltf::accessor::{DataType, Dimensions};
use ::gltf::buffer::Data;
use ::gltf::Accessor;

/// The accessor's elements as `N` floats each, normalized integers mapped to
/// 0 to 1 (or -1 to 1), or `None` when it is not `N` wide or its bytes run past
/// its buffer.
pub(super) fn read<const N: usize>(accessor: &Accessor, buffers: &[Data]) -> Option<Vec<[f32; N]>> {
    if width(accessor.dimensions()) != N {
        return None;
    }
    let count = accessor.count();
    let kind = accessor.data_type();
    let normalized = accessor.normalized();
    let mut out = vec![[0.0_f32; N]; count];
    if let Some(view) = accessor.view() {
        let bytes = view_bytes(&view, buffers)?;
        let element = kind.size() * N;
        let stride = view.stride().unwrap_or(element).max(element);
        let start = accessor.offset();
        if count > 0 && start + stride * (count - 1) + element > bytes.len() {
            return None;
        }
        for (i, slot) in out.iter_mut().enumerate() {
            let at = start + stride * i;
            for (c, v) in slot.iter_mut().enumerate() {
                *v = component(&bytes[at + c * kind.size()..], kind, normalized);
            }
        }
    }
    if let Some(sparse) = accessor.sparse() {
        let n = sparse.count();
        let indices = sparse.indices();
        let index_bytes = view_bytes(&indices.view(), buffers)?;
        let index_size = indices.index_type().size();
        let index_start = indices.offset();
        let values = sparse.values();
        let value_bytes = view_bytes(&values.view(), buffers)?;
        let value_start = values.offset();
        let element = kind.size() * N;
        if n > 0
            && (index_start + index_size * n > index_bytes.len()
                || value_start + element * n > value_bytes.len())
        {
            return None;
        }
        for k in 0..n {
            let at = &index_bytes[index_start + k * index_size..];
            let target = match index_size {
                1 => usize::from(at[0]),
                2 => usize::from(u16::from_le_bytes([at[0], at[1]])),
                _ => u32::from_le_bytes([at[0], at[1], at[2], at[3]]) as usize,
            };
            let Some(slot) = out.get_mut(target) else {
                continue;
            };
            let at = value_start + k * element;
            for (c, v) in slot.iter_mut().enumerate() {
                *v = component(&value_bytes[at + c * kind.size()..], kind, normalized);
            }
        }
    }
    Some(out)
}

/// Index lists and joint numbers: unsigned integers, read exactly (a float
/// holds only 24 bits).
pub(super) fn read_indices(accessor: &Accessor, buffers: &[Data]) -> Option<Vec<u32>> {
    let kind = accessor.data_type();
    let size = kind.size();
    let (Some(view), None, false) = (accessor.view(), accessor.sparse(), kind == DataType::F32)
    else {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        return read::<1>(accessor, buffers).map(|v| v.into_iter().map(|[i]| i as u32).collect());
    };
    let bytes = view_bytes(&view, buffers)?;
    let stride = view.stride().unwrap_or(size).max(size);
    let count = accessor.count();
    let start = accessor.offset();
    if count > 0 && start + stride * (count - 1) + size > bytes.len() {
        return None;
    }
    Some(
        (0..count)
            .map(|i| {
                let b = &bytes[start + stride * i..];
                match size {
                    1 => u32::from(b[0]),
                    2 => u32::from(u16::from_le_bytes([b[0], b[1]])),
                    _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                }
            })
            .collect(),
    )
}

fn width(d: Dimensions) -> usize {
    match d {
        Dimensions::Scalar => 1,
        Dimensions::Vec2 => 2,
        Dimensions::Vec3 => 3,
        Dimensions::Vec4 | Dimensions::Mat2 => 4,
        Dimensions::Mat3 => 9,
        Dimensions::Mat4 => 16,
    }
}

fn view_bytes<'a>(view: &::gltf::buffer::View, buffers: &'a [Data]) -> Option<&'a [u8]> {
    let buffer = buffers.get(view.buffer().index())?;
    buffer
        .0
        .get(view.offset()..view.offset().checked_add(view.length())?)
}

#[allow(clippy::cast_precision_loss)]
fn component(b: &[u8], kind: DataType, normalized: bool) -> f32 {
    match kind {
        DataType::I8 => {
            let v = f32::from(i8::from_le_bytes([b[0]]));
            if normalized {
                (v / 127.0).max(-1.0)
            } else {
                v
            }
        }
        DataType::U8 => {
            let v = f32::from(b[0]);
            if normalized {
                v / 255.0
            } else {
                v
            }
        }
        DataType::I16 => {
            let v = f32::from(i16::from_le_bytes([b[0], b[1]]));
            if normalized {
                (v / 32767.0).max(-1.0)
            } else {
                v
            }
        }
        DataType::U16 => {
            let v = f32::from(u16::from_le_bytes([b[0], b[1]]));
            if normalized {
                v / 65535.0
            } else {
                v
            }
        }
        DataType::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
        DataType::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
    }
}

#[cfg(test)]
#[path = "accessor_tests.rs"]
mod tests;
