//! glTF 2.0 and GLB: the default scene's meshes, materials and node animations.
//!
//! Skins and morph targets are not applied; a skinned mesh shows in its bind
//! pose.

use super::{
    indexed, Animation, AnimationChannel, Format, Interpolation, LoadError, Model, ModelMaterial,
    ModelNode, ModelPart, Target,
};
use crate::mesh::Mesh;
use ::gltf::animation::util::ReadOutputs;
use ::gltf::mesh::Mode;
use glam::{Quat, Vec3, Vec4};
use std::collections::hash_map::{Entry, HashMap};
use std::path::Path;

pub(super) fn read(
    bytes: &[u8],
    format: Format,
    base: Option<&Path>,
    progress: &mut dyn FnMut(f32),
) -> Result<Model, LoadError> {
    let parse = |e: ::gltf::Error| LoadError::Parse(e.to_string());
    let gltf = ::gltf::Gltf::from_slice(bytes).map_err(parse)?;
    let document = gltf.document;
    let buffers = ::gltf::import_buffers(&document, base, gltf.blob).map_err(parse)?;
    progress(0.2);

    let nodes = nodes(&document);
    let materials: Vec<ModelMaterial> = document
        .materials()
        .map(|m| material(&m, base, &buffers))
        .collect();
    progress(0.3);

    let placed = placed_meshes(&document);
    let total: usize = placed
        .iter()
        .filter_map(|&(_, m)| document.meshes().nth(m))
        .map(|m| m.primitives().len())
        .sum();
    let mut done = 0_usize;
    let mut meshes: HashMap<(usize, usize), (Mesh, usize)> = HashMap::new();
    let mut parts = Vec::new();
    for (node, mesh_index) in placed {
        let Some(mesh) = document.meshes().nth(mesh_index) else {
            continue;
        };
        for primitive in mesh.primitives() {
            done += 1;
            #[allow(clippy::cast_precision_loss)]
            progress(0.3 + 0.7 * done as f32 / total.max(1) as f32);
            let key = (mesh_index, primitive.index());
            let (triangles, source) = match meshes.entry(key) {
                Entry::Occupied(read) => read.get().clone(),
                Entry::Vacant(slot) => {
                    let Some(read) = primitive_mesh(&primitive, &buffers, mesh.name()) else {
                        continue;
                    };
                    slot.insert(read).clone()
                }
            };
            let material = primitive
                .material()
                .index()
                .filter(|&i| i < materials.len());
            parts.push(ModelPart::new(triangles, material, Some(node), source));
        }
    }

    let animations = document
        .animations()
        .map(|a| animation(&a, &buffers))
        .filter(|a| !a.channels().is_empty())
        .collect();
    Ok(Model::new(format, parts, nodes, materials, animations))
}

/// Every node's rest transform and parent.
fn nodes(document: &::gltf::Document) -> Vec<ModelNode> {
    let mut parents = vec![None; document.nodes().len()];
    for node in document.nodes() {
        for child in node.children() {
            if let Some(slot) = parents.get_mut(child.index()) {
                *slot = Some(node.index());
            }
        }
    }
    document
        .nodes()
        .map(|n| {
            let (t, r, s) = n.transform().decomposed();
            ModelNode::new(
                parents[n.index()],
                Vec3::from(t),
                Quat::from_array(r).normalize(),
                Vec3::from(s),
            )
        })
        .collect()
}

/// `(node, mesh)` for each node with a mesh in the default scene, or in the
/// first scene, or anywhere when the file has no scene.
fn placed_meshes(document: &::gltf::Document) -> Vec<(usize, usize)> {
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next());
    let mut out = Vec::new();
    let Some(scene) = scene else {
        for node in document.nodes() {
            if let Some(mesh) = node.mesh() {
                out.push((node.index(), mesh.index()));
            }
        }
        return out;
    };
    let mut stack: Vec<::gltf::Node> = scene.nodes().collect();
    let mut seen = vec![false; document.nodes().len()];
    while let Some(node) = stack.pop() {
        if std::mem::replace(&mut seen[node.index()], true) {
            continue;
        }
        if let Some(mesh) = node.mesh() {
            out.push((node.index(), mesh.index()));
        }
        stack.extend(node.children());
    }
    out.sort_unstable();
    out
}

/// A primitive's triangles and how many vertices the file gave it.
fn primitive_mesh(
    primitive: &::gltf::Primitive,
    buffers: &[::gltf::buffer::Data],
    name: Option<&str>,
) -> Option<(Mesh, usize)> {
    let reader = primitive.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
    let positions: Vec<[f32; 3]> = reader.read_positions()?.collect();
    let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(Iterator::collect);
    let uvs: Option<Vec<[f32; 2]>> = reader.read_tex_coords(0).map(|t| t.into_f32().collect());
    let listed: Vec<u32> = match reader.read_indices() {
        Some(indices) => indices.into_u32().collect(),
        None => indexed::sequence(positions.len()),
    };
    let indices = match primitive.mode() {
        Mode::Triangles => listed,
        Mode::TriangleStrip => strip(&listed),
        Mode::TriangleFan => fan(&listed),
        _ => return None,
    };
    let mesh = indexed::mesh(
        name.unwrap_or("gltf"),
        &positions,
        normals.as_deref(),
        uvs.as_deref(),
        &indices,
    );
    Some((mesh, positions.len()))
}

fn strip(indices: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for i in 0..indices.len().saturating_sub(2) {
        if i % 2 == 0 {
            out.extend_from_slice(&[indices[i], indices[i + 1], indices[i + 2]]);
        } else {
            out.extend_from_slice(&[indices[i + 1], indices[i], indices[i + 2]]);
        }
    }
    out
}

fn fan(indices: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for i in 1..indices.len().saturating_sub(1) {
        out.extend_from_slice(&[indices[0], indices[i], indices[i + 1]]);
    }
    out
}

fn material(
    m: &::gltf::Material,
    base: Option<&Path>,
    buffers: &[::gltf::buffer::Data],
) -> ModelMaterial {
    let pbr = m.pbr_metallic_roughness();
    let mut color = pbr.base_color_factor();
    if let Some(info) = pbr.base_color_texture() {
        let source = info.texture().source().source();
        if let Some(avg) = ::gltf::image::Data::from_source(source, base, buffers)
            .ok()
            .and_then(|data| average_color(&data))
        {
            for (c, a) in color.iter_mut().zip(avg) {
                *c *= a;
            }
        }
    }
    ModelMaterial::new(m.name().unwrap_or(""), color)
        .with_finish(pbr.metallic_factor(), pbr.roughness_factor())
}

/// The mean linear colour of an 8-bit sRGB texture, sampled on a grid.
fn average_color(data: &::gltf::image::Data) -> Option<[f32; 4]> {
    use ::gltf::image::Format as F;
    let channels = match data.format {
        F::R8G8B8 => 3,
        F::R8G8B8A8 => 4,
        _ => return None,
    };
    let pixels = data.pixels.len() / channels;
    if pixels == 0 {
        return None;
    }
    let step = (pixels / 4096).max(1);
    let mut sum = [0.0_f64; 4];
    let mut n = 0_u32;
    for px in data.pixels.chunks_exact(channels).step_by(step) {
        for c in 0..3 {
            sum[c] += f64::from((f32::from(px[c]) / 255.0).powf(2.2));
        }
        sum[3] += f64::from(px.get(3).map_or(1.0, |&a| f32::from(a) / 255.0));
        n += 1;
    }
    #[allow(clippy::cast_possible_truncation)]
    Some(sum.map(|s| (s / f64::from(n)) as f32))
}

fn animation(a: &::gltf::Animation, buffers: &[::gltf::buffer::Data]) -> Animation {
    let channels = a
        .channels()
        .filter_map(|channel| {
            let reader = channel.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
            let times: Vec<f32> = reader.read_inputs()?.collect();
            let (target, values): (Target, Vec<Vec4>) = match reader.read_outputs()? {
                ReadOutputs::Translations(it) => (
                    Target::Translation,
                    it.map(|v| Vec3::from(v).extend(0.0)).collect(),
                ),
                ReadOutputs::Rotations(it) => {
                    (Target::Rotation, it.into_f32().map(Vec4::from).collect())
                }
                ReadOutputs::Scales(it) => (
                    Target::Scale,
                    it.map(|v| Vec3::from(v).extend(0.0)).collect(),
                ),
                ReadOutputs::MorphTargetWeights(_) => return None,
            };
            let interpolation = match channel.sampler().interpolation() {
                ::gltf::animation::Interpolation::Step => Interpolation::Step,
                ::gltf::animation::Interpolation::Linear => Interpolation::Linear,
                ::gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
            };
            Some(AnimationChannel::new(
                channel.target().node().index(),
                target,
                interpolation,
                times,
                values,
            ))
        })
        .collect();
    Animation::new(a.name().unwrap_or(""), channels)
}

#[cfg(test)]
#[path = "gltf_tests.rs"]
mod tests;
