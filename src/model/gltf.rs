//! glTF 2.0 and GLB: the default scene's meshes, materials, textures, vertex
//! colours, skins, morph targets and node animations.
//!
//! Draco and meshopt compression are decoded first, in [`compressed`]; Basis
//! Universal (KTX2) textures are transcoded with the other pictures.

use super::picture::{ModelImage, Wrap};
use super::skin::{ModelSkin, PartMorph, PartSkin};
use super::texture::{AlphaMode, ModelTexture};
use super::{accessor, compressed};
use super::{
    indexed, Animation, AnimationChannel, Format, Interpolation, LoadError, Model, ModelMaterial,
    ModelNode, ModelPart, Target,
};
use ::gltf::json::validation::{Error as Invalid, Validate};
use ::gltf::mesh::{Mode, Semantic};
use glam::{Mat4, Quat, Vec3, Vec4};
use std::collections::hash_map::{Entry, HashMap};
use std::path::Path;
use std::sync::Arc;

/// Extensions a file may require that are read, or safe to draw without.
const READ: &[&str] = &[
    "KHR_mesh_quantization",
    "KHR_texture_transform",
    "KHR_materials_emissive_strength",
    "KHR_materials_unlit",
    "KHR_materials_pbrSpecularGlossiness",
    "KHR_materials_ior",
    "KHR_materials_specular",
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_materials_clearcoat",
    "KHR_materials_sheen",
    "KHR_materials_iridescence",
    "KHR_materials_anisotropy",
    "KHR_materials_dispersion",
    "KHR_materials_variants",
    "KHR_lights_punctual",
    "EXT_texture_webp",
    "KHR_texture_basisu",
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_meshopt_compression",
    "EXT_mesh_gpu_instancing",
    "KHR_node_visibility",
];

/// Material extensions drawn only approximately, named for the viewer.
const APPROXIMATED: &[(&str, &str)] = &[
    ("KHR_materials_transmission", "glass and transmission"),
    ("KHR_materials_volume", "volume"),
    ("KHR_materials_clearcoat", "clearcoat"),
    ("KHR_materials_sheen", "sheen"),
    ("KHR_materials_iridescence", "iridescence"),
    ("KHR_materials_anisotropy", "anisotropy"),
    ("KHR_materials_dispersion", "dispersion"),
    ("KHR_materials_specular", "specular colour"),
    (
        "KHR_materials_pbrSpecularGlossiness",
        "specular-glossiness materials",
    ),
];

pub(super) fn read(
    bytes: &[u8],
    format: Format,
    base: Option<&Path>,
    progress: &mut dyn FnMut(f32),
) -> Result<Model, LoadError> {
    let (document, blob, pointers) = document(bytes)?;
    check(&document)?;
    let (document, buffers) = compressed::load(document, base, blob)?;
    progress(0.2);

    let nodes = nodes(&document);
    let mut images = Images::new(&document, base, &buffers);
    let materials: Vec<ModelMaterial> = document
        .materials()
        .map(|m| material(&m, &mut images))
        .collect();
    progress(0.4);

    let placed = placed_meshes(&document);
    let total: usize = placed
        .iter()
        .filter_map(|&(_, m)| document.meshes().nth(m))
        .map(|m| m.primitives().len())
        .sum();
    let mut done = 0_usize;
    let mut meshes: HashMap<(usize, usize), Option<ModelPart>> = HashMap::new();
    let mut parts = Vec::new();
    let mut lines = false;
    for (node, mesh_index) in placed {
        let Some(mesh) = document.meshes().nth(mesh_index) else {
            continue;
        };
        let gnode = document.nodes().nth(node);
        let weights = gnode
            .as_ref()
            .and_then(::gltf::Node::weights)
            .or_else(|| mesh.weights())
            .unwrap_or(&[]);
        let skin = gnode.as_ref().and_then(|n| n.skin()).map(|s| s.index());
        for primitive in mesh.primitives() {
            done += 1;
            #[allow(clippy::cast_precision_loss)]
            progress(0.4 + 0.6 * done as f32 / total.max(1) as f32);
            if matches!(
                primitive.mode(),
                Mode::Lines | Mode::LineLoop | Mode::LineStrip
            ) {
                lines = true;
                continue;
            }
            let key = (mesh_index, primitive.index());
            let read = match meshes.entry(key) {
                Entry::Occupied(read) => read.get().clone(),
                Entry::Vacant(slot) => slot
                    .insert(primitive_part(&primitive, &buffers, mesh.name()))
                    .clone(),
            };
            let Some(read) = read else {
                continue;
            };
            let material = primitive
                .material()
                .index()
                .filter(|&i| i < materials.len());
            let mut part = read.placed(material, Some(node));
            if let Some(morph) = part.morph().cloned() {
                part = part.with_morph(morph.with_weights(weights));
            }
            if let Some(skin) = skin {
                part = part.with_skin_index(skin);
            }
            match gnode
                .as_ref()
                .and_then(|n| instances(&document, n, &buffers))
            {
                Some(matrices) => {
                    parts.extend(matrices.into_iter().map(|m| part.clone().with_instance(m)))
                }
                None => parts.push(part),
            }
        }
    }

    let skins = document.skins().map(|s| skin(&s, &buffers)).collect();
    let animations = document
        .animations()
        .map(|a| animation(&a, &buffers))
        .filter(|a| !a.channels().is_empty())
        .collect();
    let mut unsupported = unsupported(&document);
    if lines {
        unsupported.push("lines".into());
    }
    if pointers {
        unsupported.push("animated materials and lights".into());
    }
    if images.failed {
        unsupported.push("some textures".into());
    }
    Ok(Model::new(format, parts, nodes, materials, animations)
        .with_images(
            images
                .decoded
                .into_iter()
                .map(|i| i.unwrap_or_else(ModelImage::placeholder))
                .collect(),
        )
        .with_skins(skins)
        .with_unsupported(unsupported))
}

/// The document, the GLB's binary chunk, and whether animation channels
/// this module does not play (`KHR_animation_pointer`) were left out: the
/// glTF crate cannot read a channel without a node.
fn document(bytes: &[u8]) -> Result<(::gltf::Document, Option<Vec<u8>>, bool), LoadError> {
    let parse = |e: &dyn std::fmt::Display| LoadError::Parse(e.to_string());
    let (json, blob) = if bytes.starts_with(b"glTF") {
        let glb = ::gltf::binary::Glb::from_slice(bytes).map_err(|e| parse(&e))?;
        (
            glb.json.into_owned(),
            glb.bin.map(std::borrow::Cow::into_owned),
        )
    } else {
        (bytes.to_vec(), None)
    };
    let mut value: ::gltf::json::Value =
        ::gltf::json::deserialize::from_slice(&json).map_err(|e| parse(&e))?;
    let mut dropped = false;
    if let Some(animations) = value.get_mut("animations").and_then(|a| a.as_array_mut()) {
        for animation in animations {
            if let Some(channels) = animation.get_mut("channels").and_then(|c| c.as_array_mut()) {
                let before = channels.len();
                channels.retain(|c| {
                    let target = &c["target"];
                    let path = target["path"].as_str().unwrap_or("");
                    target.get("node").is_some()
                        && matches!(path, "translation" | "rotation" | "scale" | "weights")
                });
                dropped |= channels.len() != before;
            }
        }
    }
    let root: ::gltf::json::Root =
        ::gltf::json::deserialize::from_value(value).map_err(|e| parse(&e))?;
    Ok((
        ::gltf::Document::from_json_without_validation(root),
        blob,
        dropped,
    ))
}

/// Refuse a file that needs an extension this module cannot read, by name,
/// and check the rest of the document as the glTF crate would.
fn check(document: &::gltf::Document) -> Result<(), LoadError> {
    let missing: Vec<&str> = document
        .extensions_required()
        .filter(|e| !READ.contains(e))
        .collect();
    if let Some(first) = missing.first() {
        return Err(LoadError::Unsupported(friendly(first).to_string()));
    }
    let root = document.as_json();
    let mut problem = None;
    root.validate(root, ::gltf::json::Path::new, &mut |path, error| {
        let path = path().to_string();
        let extension =
            path.starts_with("extensionsRequired") || path.starts_with("extensionsUsed");
        // A texture may name its image only in an extension (WebP, KTX2).
        let sourceless = path.starts_with("textures[") && path.ends_with("].source");
        // An accessor without a view reads as zeros, or is filled by Draco.
        let viewless = path.starts_with("accessors[") && path.ends_with("].bufferView");
        if problem.is_none()
            && !(extension && error == Invalid::Unsupported)
            && !sourceless
            && !viewless
        {
            problem = Some(format!("{path}: {error}"));
        }
    });
    problem.map_or(Ok(()), |p| Err(LoadError::Parse(p)))
}

fn friendly(extension: &str) -> &str {
    match extension {
        "KHR_draco_mesh_compression" => "Draco mesh compression",
        "EXT_meshopt_compression" | "KHR_meshopt_compression" => "meshopt compression",
        "KHR_texture_basisu" => "Basis Universal (KTX2) textures",
        other => other,
    }
}

/// What the document uses that is not drawn, or drawn only roughly.
fn unsupported(document: &::gltf::Document) -> Vec<String> {
    let mut out: Vec<String> = document
        .extensions_used()
        .filter_map(|e| APPROXIMATED.iter().find(|(name, _)| *name == e))
        .map(|(_, what)| (*what).to_string())
        .collect();
    let animated_weights = document.animations().any(|a| {
        a.channels()
            .any(|c| c.target().property() == ::gltf::animation::Property::MorphTargetWeights)
    });
    if animated_weights {
        out.push("morph target animation".into());
    }
    if document.scenes().len() > 1 {
        out.push("scenes other than the first".into());
    }
    out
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
        // KHR_node_visibility hides a node and everything under it.
        let hidden = node
            .extension_value("KHR_node_visibility")
            .and_then(|v| v.get("visible"))
            .and_then(::gltf::json::Value::as_bool)
            == Some(false);
        if hidden {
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

/// A primitive's triangles (points as small solids) and their per-vertex
/// colours, UV sets, skin weights and morph targets, before placing.
fn primitive_part(
    primitive: &::gltf::Primitive,
    buffers: &[::gltf::buffer::Data],
    name: Option<&str>,
) -> Option<ModelPart> {
    let attribute = |s: Semantic| primitive.get(&s);
    let positions: Vec<[f32; 3]> = accessor::read(&attribute(Semantic::Positions)?, buffers)?;
    let n = positions.len();
    let sized = |v: Vec<[f32; 4]>| (v.len() == n).then_some(v);
    let normals: Option<Vec<[f32; 3]>> =
        attribute(Semantic::Normals).and_then(|a| accessor::read(&a, buffers));
    let colors: Option<Vec<[f32; 4]>> = attribute(Semantic::Colors(0)).and_then(|a| {
        accessor::read::<4>(&a, buffers).or_else(|| {
            accessor::read::<3>(&a, buffers)
                .map(|v| v.into_iter().map(|[r, g, b]| [r, g, b, 1.0]).collect())
        })
    });
    let uv_sets: Vec<Vec<[f32; 2]>> = (0..4)
        .map_while(|set| attribute(Semantic::TexCoords(set)))
        .map(|a| accessor::read(&a, buffers).unwrap_or_default())
        .collect();
    let listed: Vec<u32> = match primitive.indices() {
        Some(a) => accessor::read_indices(&a, buffers)?,
        None => indexed::sequence(n),
    };
    if primitive.mode() == Mode::Points {
        let mesh = indexed::points(name.unwrap_or("gltf"), &positions, &listed);
        let part = ModelPart::new(mesh, None, None, n);
        return Some(match colors.and_then(sized) {
            Some(c) => part.with_colors(indexed::spread_points(&c, &listed, &positions)),
            None => part,
        });
    }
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
        uv_sets.first().map(Vec::as_slice),
        &indices,
    );
    let mut part = ModelPart::new(mesh, None, None, n);
    if let Some(c) = colors.and_then(sized) {
        part = part.with_colors(indexed::flatten(&c, &indices, n));
    }
    let sets: Vec<Arc<[[f32; 2]]>> = uv_sets
        .iter()
        .map(|uv| {
            if uv.len() == n {
                indexed::flatten(uv, &indices, n).into()
            } else {
                Arc::from(vec![[0.0; 2]; part.mesh().vertex_count() as usize])
            }
        })
        .collect();
    part = part.with_texcoords(sets);
    let joints = attribute(Semantic::Joints(0)).and_then(|a| accessor::read::<4>(&a, buffers));
    let weights = attribute(Semantic::Weights(0)).and_then(|a| accessor::read::<4>(&a, buffers));
    if let (Some(j), Some(w)) = (joints, weights) {
        if j.len() == n && w.len() == n {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let j: Vec<[u16; 4]> = j.iter().map(|v| v.map(|x| x as u16)).collect();
            part = part.with_skin(PartSkin::new(
                indexed::flatten(&j, &indices, n),
                indexed::flatten(&w, &indices, n),
            ));
        }
    }
    let targets: Vec<Vec<[f32; 3]>> = primitive
        .morph_targets()
        .map(|t| {
            t.positions()
                .and_then(|a| accessor::read::<3>(&a, buffers))
                .filter(|d| d.len() == n)
                .map_or_else(Vec::new, |d| indexed::flatten(&d, &indices, n))
        })
        .collect();
    if !targets.is_empty() {
        part = part.with_morph(PartMorph::new(targets));
    }
    Some(part)
}

/// The copies `EXT_mesh_gpu_instancing` draws of a node's mesh, each placed
/// within the node.
fn instances(
    document: &::gltf::Document,
    node: &::gltf::Node,
    buffers: &[::gltf::buffer::Data],
) -> Option<Vec<Mat4>> {
    let attributes = node
        .extension_value("EXT_mesh_gpu_instancing")?
        .get("attributes")?;
    let accessor = |name: &str| {
        let index = attributes.get(name).and_then(serde_json_index)?;
        document.accessors().nth(index)
    };
    let t: Option<Vec<[f32; 3]>> =
        accessor("TRANSLATION").and_then(|a| accessor::read(&a, buffers));
    let r: Option<Vec<[f32; 4]>> = accessor("ROTATION").and_then(|a| accessor::read(&a, buffers));
    let s: Option<Vec<[f32; 3]>> = accessor("SCALE").and_then(|a| accessor::read(&a, buffers));
    let count = [
        t.as_ref().map(Vec::len),
        r.as_ref().map(Vec::len),
        s.as_ref().map(Vec::len),
    ]
    .into_iter()
    .flatten()
    .min()?;
    Some(
        (0..count)
            .map(|i| {
                Mat4::from_scale_rotation_translation(
                    s.as_ref().map_or(Vec3::ONE, |v| Vec3::from(v[i])),
                    r.as_ref()
                        .map_or(Quat::IDENTITY, |v| Quat::from_array(v[i]).normalize()),
                    t.as_ref().map_or(Vec3::ZERO, |v| Vec3::from(v[i])),
                )
            })
            .collect(),
    )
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

/// The file's images, decoded the first time a material uses one.
struct Images<'a> {
    document: &'a ::gltf::Document,
    base: Option<&'a Path>,
    buffers: &'a [::gltf::buffer::Data],
    decoded: Vec<Option<ModelImage>>,
    tried: Vec<bool>,
    failed: bool,
}

impl<'a> Images<'a> {
    fn new(
        document: &'a ::gltf::Document,
        base: Option<&'a Path>,
        buffers: &'a [::gltf::buffer::Data],
    ) -> Self {
        let n = document.images().len();
        Self {
            document,
            base,
            buffers,
            decoded: vec![None; n],
            tried: vec![false; n],
            failed: false,
        }
    }

    /// The texture `info` points at, when its image decodes.
    fn texture(&mut self, info: &::gltf::texture::Info) -> Option<ModelTexture> {
        let mut out = self.plain(&info.texture(), info.tex_coord())?;
        if let Some(t) = info.texture_transform() {
            if let Some(set) = t.tex_coord() {
                out = ModelTexture::new(out.image(), set as usize).with_wrap(out.wrap());
            }
            out = out.with_transform(t.offset(), t.rotation(), t.scale());
        }
        Some(out)
    }

    /// `texture` read through UV set `tex_coord`, without a transform.
    fn plain(&mut self, texture: &::gltf::Texture, tex_coord: u32) -> Option<ModelTexture> {
        let index = self.source(texture)?;
        let sampler = texture.sampler();
        let wrap = |w: ::gltf::texture::WrappingMode| match w {
            ::gltf::texture::WrappingMode::ClampToEdge => Wrap::ClampToEdge,
            ::gltf::texture::WrappingMode::MirroredRepeat => Wrap::MirroredRepeat,
            ::gltf::texture::WrappingMode::Repeat => Wrap::Repeat,
        };
        Some(
            ModelTexture::new(index, tex_coord as usize)
                .with_wrap([wrap(sampler.wrap_s()), wrap(sampler.wrap_t())]),
        )
    }

    /// The image index a texture shows: its WebP source when it has one,
    /// else its own, else none.
    fn source(&mut self, texture: &::gltf::Texture) -> Option<usize> {
        let webp = texture
            .extension_value("EXT_texture_webp")
            .and_then(|v| v.get("source"))
            .and_then(serde_json_index);
        let basisu = texture
            .extension_value("KHR_texture_basisu")
            .and_then(|v| v.get("source"))
            .and_then(serde_json_index);
        let own = self
            .document
            .as_json()
            .textures
            .get(texture.index())
            .map(|t| t.source.value());
        [webp, basisu, own]
            .into_iter()
            .flatten()
            .find(|&i| self.decode(i))
    }

    fn decode(&mut self, index: usize) -> bool {
        if index >= self.decoded.len() {
            return false;
        }
        if !std::mem::replace(&mut self.tried[index], true) {
            let image = self.document.images().nth(index);
            self.decoded[index] = image
                .and_then(|i| self.bytes(&i))
                .and_then(|b| ModelImage::decode(&b));
            self.failed |= self.decoded[index].is_none();
        }
        self.decoded[index].is_some()
    }

    fn bytes(&self, image: &::gltf::image::Image) -> Option<Vec<u8>> {
        match image.source() {
            ::gltf::image::Source::View { view, .. } => {
                let buffer = self.buffers.get(view.buffer().index())?;
                let end = view.offset().checked_add(view.length())?;
                buffer.0.get(view.offset()..end).map(<[u8]>::to_vec)
            }
            ::gltf::image::Source::Uri { uri, .. } => {
                if let Some(data) = uri.strip_prefix("data:") {
                    let (_, payload) = data.split_once(";base64,")?;
                    return super::base64::decode(payload);
                }
                let path = percent_decode(uri);
                std::fs::read(self.base?.join(path)).ok()
            }
        }
    }
}

fn serde_json_index(v: &::gltf::json::Value) -> Option<usize> {
    v.as_u64().and_then(|i| usize::try_from(i).ok())
}

fn percent_decode(uri: &str) -> String {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(v) = u8::from_str_radix(uri.get(i + 1..i + 3).unwrap_or(""), 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn material(m: &::gltf::Material, images: &mut Images) -> ModelMaterial {
    let pbr = m.pbr_metallic_roughness();
    let factor = pbr.base_color_factor();
    let mut out = ModelMaterial::new(m.name().unwrap_or(""), factor)
        .with_finish(pbr.metallic_factor(), pbr.roughness_factor())
        .with_double_sided(m.double_sided())
        .with_unlit(m.unlit())
        .with_alpha_mode(match m.alpha_mode() {
            ::gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
            ::gltf::material::AlphaMode::Mask => AlphaMode::Mask(m.alpha_cutoff().unwrap_or(0.5)),
            ::gltf::material::AlphaMode::Blend => AlphaMode::Blend,
        });
    if let Some(info) = pbr.base_color_texture() {
        if let Some(texture) = images.texture(&info) {
            let average = images.decoded[texture.image()]
                .as_ref()
                .map_or([1.0; 4], ModelImage::average);
            out = out.with_base_color_texture(texture, average);
        }
    }
    if let Some(normal) = m.normal_texture() {
        if let Some(texture) = images.plain(&normal.texture(), normal.tex_coord()) {
            out = out.with_normal_texture(texture, normal.scale());
        }
    }
    let strength = m.emissive_strength().unwrap_or(1.0);
    let emissive = m.emissive_factor().map(|c| c * strength);
    let emissive_texture = m.emissive_texture().and_then(|info| images.texture(&info));
    out.with_emissive(emissive, emissive_texture)
}

fn skin(s: &::gltf::Skin, buffers: &[::gltf::buffer::Data]) -> ModelSkin {
    let joints: Vec<usize> = s.joints().map(|j| j.index()).collect();
    let inverse: Vec<Mat4> = s
        .inverse_bind_matrices()
        .and_then(|a| accessor::read::<16>(&a, buffers))
        .map(|m| m.iter().map(Mat4::from_cols_array).collect())
        .unwrap_or_default();
    ModelSkin::new(joints, inverse)
}

fn animation(a: &::gltf::Animation, buffers: &[::gltf::buffer::Data]) -> Animation {
    use ::gltf::animation::Property;
    let channels = a
        .channels()
        .filter_map(|channel| {
            let sampler = channel.sampler();
            let times: Vec<f32> = accessor::read::<1>(&sampler.input(), buffers)?
                .into_iter()
                .map(|[t]| t)
                .collect();
            let output = sampler.output();
            let (target, values): (Target, Vec<Vec4>) = match channel.target().property() {
                Property::Translation => (
                    Target::Translation,
                    accessor::read::<3>(&output, buffers)?
                        .into_iter()
                        .map(|v| Vec3::from(v).extend(0.0))
                        .collect(),
                ),
                Property::Rotation => (
                    Target::Rotation,
                    accessor::read::<4>(&output, buffers)?
                        .into_iter()
                        .map(Vec4::from)
                        .collect(),
                ),
                Property::Scale => (
                    Target::Scale,
                    accessor::read::<3>(&output, buffers)?
                        .into_iter()
                        .map(|v| Vec3::from(v).extend(0.0))
                        .collect(),
                ),
                Property::MorphTargetWeights => return None,
            };
            let interpolation = match sampler.interpolation() {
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
