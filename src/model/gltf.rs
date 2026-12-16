//! glTF 2.0 and GLB: the default scene's meshes, lines and points, materials,
//! textures, vertex colours, skins, morph targets, lights, cameras and
//! animations, `KHR_animation_pointer` ones included.
//!
//! Draco and meshopt compression are decoded first, in [`compressed`]; Basis
//! Universal (KTX2) textures are transcoded with the other pictures.

use super::picture::{ModelImage, Wrap};
use super::shading::{self, MaterialLayers};
use super::skin::{ModelSkin, PartMorph, PartSkin};
use super::texture::{AlphaMode, ModelTexture};
use super::{accessor, compressed, pointer};
use super::{
    indexed, Animation, AnimationChannel, Format, Interpolation, LightKind, LoadError, Model,
    ModelCamera, ModelLight, ModelMaterial, ModelNode, ModelPart, Projection, Target, TextureSlot,
};
use ::gltf::json::validation::{Error as Invalid, Validate};
use ::gltf::mesh::{Mode, Semantic};
use glam::{Mat4, Quat, Vec3};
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
    "KHR_animation_pointer",
];

pub(super) fn read(
    bytes: &[u8],
    format: Format,
    base: Option<&Path>,
    scene: Option<usize>,
    progress: &mut dyn FnMut(f32),
) -> Result<Model, LoadError> {
    let (document, blob, pointers) = document(bytes)?;
    let read_pointers: Vec<(usize, usize, usize, Target)> = pointers
        .iter()
        .filter_map(|(a, s, p)| pointer::parse(p).map(|(i, t)| (*a, *s, i, t)))
        .collect();
    // A moving transform of a texture that is not drawn changes nothing.
    let unread_pointers = pointers
        .iter()
        .any(|(_, _, p)| pointer::parse(p).is_none() && !p.contains("/KHR_texture_transform/"));
    let animated_visibility = read_pointers.iter().any(|p| p.3 == Target::Visible);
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

    let scene = scene
        .filter(|&i| i < document.scenes().len())
        .or_else(|| document.default_scene().map(|s| s.index()))
        .or_else(|| document.scenes().next().map(|s| s.index()));
    let placed = placed_meshes(&document, animated_visibility, scene);
    let total: usize = placed
        .iter()
        .filter_map(|&(_, m)| document.meshes().nth(m))
        .map(|m| m.primitives().len())
        .sum();
    let mut done = 0_usize;
    let mut meshes: HashMap<(usize, usize), Option<ModelPart>> = HashMap::new();
    let mut parts = Vec::new();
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
        .map(|a| animation(&a, &buffers, &read_pointers))
        .filter(|a| !a.channels().is_empty())
        .collect();
    let mut unsupported = Vec::new();
    if unread_pointers {
        unsupported.push("some animated values".into());
    }
    if images.failed {
        unsupported.push("some textures".into());
    }
    let missing = std::mem::take(&mut images.missing);
    Ok(Model::new(format, parts, nodes, materials, animations)
        .with_images(
            images
                .decoded
                .into_iter()
                .map(|i| i.unwrap_or_else(ModelImage::placeholder))
                .collect(),
        )
        .with_skins(skins)
        .with_lights(lights(&document), light_nodes(&document))
        .with_cameras(cameras(&document))
        .with_scenes(scene_names(&document), scene)
        .with_unsupported(unsupported)
        .with_missing(missing))
}

/// `(animation, sampler, pointer)` of a `KHR_animation_pointer` channel.
type Pointer = (usize, usize, String);

/// The document, the GLB's binary chunk, and the `KHR_animation_pointer`
/// channels, taken out because the glTF crate cannot read a channel without
/// a node.
/// A parsed document, its GLB binary chunk and its pointer channels.
type Parsed = (::gltf::Document, Option<Vec<u8>>, Vec<Pointer>);

fn document(bytes: &[u8]) -> Result<Parsed, LoadError> {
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
    let mut pointers = Vec::new();
    if let Some(animations) = value.get_mut("animations").and_then(|a| a.as_array_mut()) {
        for (a, animation) in animations.iter_mut().enumerate() {
            if let Some(channels) = animation.get_mut("channels").and_then(|c| c.as_array_mut()) {
                channels.retain(|c| {
                    let target = &c["target"];
                    let path = target["path"].as_str().unwrap_or("");
                    if target.get("node").is_some()
                        && matches!(path, "translation" | "rotation" | "scale" | "weights")
                    {
                        return true;
                    }
                    let pointer = target["extensions"]["KHR_animation_pointer"]["pointer"]
                        .as_str()
                        .unwrap_or("");
                    let sampler = c["sampler"].as_u64().and_then(|s| usize::try_from(s).ok());
                    pointers.push((a, sampler.unwrap_or(usize::MAX), pointer.to_string()));
                    false
                });
            }
        }
    }
    let root: ::gltf::json::Root =
        ::gltf::json::deserialize::from_value(value).map_err(|e| parse(&e))?;
    Ok((
        ::gltf::Document::from_json_without_validation(root),
        blob,
        pointers,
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
        let allowed = (extension && error == Invalid::Unsupported) || sourceless || viewless;
        if problem.is_none() && !allowed {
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
            .with_visible(!hidden(&n))
        })
        .collect()
}

/// Whether `KHR_node_visibility` hides the node and everything under it.
fn hidden(node: &::gltf::Node) -> bool {
    node.extension_value("KHR_node_visibility")
        .and_then(|v| v.get("visible"))
        .and_then(::gltf::json::Value::as_bool)
        == Some(false)
}

/// Each scene's name, or "Scene N" (counting from 1) for one without.
fn scene_names(document: &::gltf::Document) -> Vec<String> {
    document
        .scenes()
        .map(|s| {
            s.name()
                .filter(|n| !n.trim().is_empty())
                .map_or_else(|| format!("Scene {}", s.index() + 1), str::to_owned)
        })
        .collect()
}

/// `(node, mesh)` for each node with a mesh in scene `scene`, or anywhere
/// when the file has no scene. Hidden nodes are left out unless an
/// animation can show them.
fn placed_meshes(
    document: &::gltf::Document,
    keep_hidden: bool,
    scene: Option<usize>,
) -> Vec<(usize, usize)> {
    let scene = scene.and_then(|i| document.scenes().nth(i));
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
        if hidden(&node) && !keep_hidden {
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
    if let Some(segments) = segments(primitive.mode(), &listed) {
        let mesh = indexed::lines(name.unwrap_or("gltf"), &positions, &segments);
        let part = ModelPart::new(mesh, None, None, n);
        return Some(match colors.and_then(sized) {
            Some(c) => part.with_colors(indexed::spread_lines(&c, &segments)),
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

/// The vertex pairs a line primitive joins, or `None` for other modes.
fn segments(mode: Mode, listed: &[u32]) -> Option<Vec<[u32; 2]>> {
    let pairs = |v: &[u32]| v.windows(2).map(|w| [w[0], w[1]]).collect::<Vec<_>>();
    Some(match mode {
        Mode::Lines => listed.chunks_exact(2).map(|w| [w[0], w[1]]).collect(),
        Mode::LineStrip => pairs(listed),
        Mode::LineLoop => {
            let mut out = pairs(listed);
            if let (Some(&first), Some(&last)) = (listed.first(), listed.last()) {
                if listed.len() > 2 {
                    out.push([last, first]);
                }
            }
            out
        }
        _ => return None,
    })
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
    /// The files named that could not be read.
    missing: Vec<String>,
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
            missing: Vec::new(),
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

    /// A texture named in an extension's JSON `{index, texCoord, extensions}`.
    fn json(&mut self, info: &::gltf::json::Value) -> Option<ModelTexture> {
        let texture = self
            .document
            .textures()
            .nth(serde_json_index(&info["index"])?)?;
        let set = info["texCoord"].as_u64().unwrap_or(0);
        let mut out = self.plain(&texture, u32::try_from(set).ok()?)?;
        let t = &info["extensions"]["KHR_texture_transform"];
        if t.is_object() {
            if let Some(set) = t["texCoord"].as_u64().and_then(|s| usize::try_from(s).ok()) {
                out = ModelTexture::new(out.image(), set).with_wrap(out.wrap());
            }
            let pair = |v: &::gltf::json::Value, d: f32| {
                [number(&v[0]).unwrap_or(d), number(&v[1]).unwrap_or(d)]
            };
            out = out.with_transform(
                pair(&t["offset"], 0.0),
                number(&t["rotation"]).unwrap_or(0.0),
                pair(&t["scale"], 1.0),
            );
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

    fn bytes(&mut self, image: &::gltf::image::Image) -> Option<Vec<u8>> {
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
                let name = percent_decode(uri);
                let bytes = self.base.and_then(|d| std::fs::read(d.join(&name)).ok());
                if bytes.is_none() {
                    self.missing.push(name);
                }
                bytes
            }
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn number(v: &::gltf::json::Value) -> Option<f32> {
    v.as_f64().map(|x| x as f32)
}

fn serde_json_index(v: &::gltf::json::Value) -> Option<usize> {
    v.as_u64().and_then(|i| usize::try_from(i).ok())
}

pub(super) fn percent_decode(uri: &str) -> String {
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
    let mut factor = pbr.base_color_factor();
    let (mut metallic, mut roughness) = (pbr.metallic_factor(), pbr.roughness_factor());
    let mut base_texture = pbr.base_color_texture().and_then(|i| images.texture(&i));
    let gloss = m.extension_value("KHR_materials_pbrSpecularGlossiness");
    if let Some(g) = gloss {
        let four =
            |v: &::gltf::json::Value, d: f32| [0, 1, 2, 3].map(|i| number(&v[i]).unwrap_or(d));
        let diffuse = four(&g["diffuseFactor"], 1.0);
        let specular = Vec3::from_slice(&four(&g["specularFactor"], 1.0)[..3]);
        // Textured values enter the conversion as their averages.
        let mut average = |key: &str| {
            let t = images.json(&g[key])?;
            let image = images.decoded[t.image()].as_ref()?;
            Some((t, image.average()))
        };
        let diffuse_map = average("diffuseTexture");
        let specular_map = average("specularGlossinessTexture");
        let mean = |map: &Option<(ModelTexture, [f32; 4])>, i: usize| map.map_or(1.0, |m| m.1[i]);
        let diffuse_rgb = Vec3::from_slice(&diffuse[..3])
            * Vec3::new(
                mean(&diffuse_map, 0),
                mean(&diffuse_map, 1),
                mean(&diffuse_map, 2),
            );
        let specular = specular
            * Vec3::new(
                mean(&specular_map, 0),
                mean(&specular_map, 1),
                mean(&specular_map, 2),
            );
        let glossiness = number(&g["glossinessFactor"]).unwrap_or(1.0) * mean(&specular_map, 3);
        let (base, m) = shading::from_specular_glossiness(diffuse_rgb, specular);
        (metallic, roughness) = (m, 1.0 - glossiness);
        // A metal's diffuse map is black: its colour comes from the specular.
        if m < 0.5 {
            factor = diffuse;
            base_texture = diffuse_map.map(|d| d.0).or(base_texture);
        } else {
            factor = [base.x, base.y, base.z, diffuse[3]];
            base_texture = None;
        }
    }
    let mut out = ModelMaterial::new(m.name().unwrap_or(""), factor)
        .with_finish(metallic, roughness)
        .with_double_sided(m.double_sided())
        .with_unlit(m.unlit())
        .with_layers(layers(m))
        .with_alpha_mode(match m.alpha_mode() {
            ::gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
            ::gltf::material::AlphaMode::Mask => AlphaMode::Mask(m.alpha_cutoff().unwrap_or(0.5)),
            ::gltf::material::AlphaMode::Blend => AlphaMode::Blend,
        });
    if let Some(texture) = base_texture {
        let average = images.decoded[texture.image()]
            .as_ref()
            .map_or([1.0; 4], ModelImage::average);
        out = out.with_base_color_texture(texture, average);
    }
    if let Some(normal) = m.normal_texture() {
        if let Some(texture) = images.plain(&normal.texture(), normal.tex_coord()) {
            out = out.with_normal_texture(texture, normal.scale());
        }
    }
    if gloss.is_none() {
        if let Some(t) = pbr
            .metallic_roughness_texture()
            .and_then(|i| images.texture(&i))
        {
            out = out.with_texture(TextureSlot::MetallicRoughness, t);
        }
    }
    if let Some(occlusion) = m.occlusion_texture() {
        if let Some(t) = images.plain(&occlusion.texture(), occlusion.tex_coord()) {
            out = out
                .with_texture(TextureSlot::Occlusion, t)
                .with_occlusion_strength(occlusion.strength());
        }
    }
    let extension = |name: &str, key: &str| m.extension_value(name).map(|e| e[key].clone());
    for (slot, name, key) in [
        (
            TextureSlot::Transmission,
            "KHR_materials_transmission",
            "transmissionTexture",
        ),
        (
            TextureSlot::Clearcoat,
            "KHR_materials_clearcoat",
            "clearcoatTexture",
        ),
        (
            TextureSlot::SheenColor,
            "KHR_materials_sheen",
            "sheenColorTexture",
        ),
    ] {
        if let Some(t) = extension(name, key).and_then(|v| images.json(&v)) {
            out = out.with_texture(slot, t);
        }
    }
    let emissive_texture = m.emissive_texture().and_then(|info| images.texture(&info));
    out.with_emissive(m.emissive_factor(), emissive_texture)
        .with_emissive_strength(m.emissive_strength().unwrap_or(1.0))
}

/// The PBR extension layers' factors.
fn layers(m: &::gltf::Material) -> MaterialLayers {
    let mut l = MaterialLayers::default();
    let get = |name: &str, key: &str| m.extension_value(name).and_then(|e| number(&e[key]));
    let rgb = |name: &str, key: &str| {
        let v = &m.extension_value(name)?[key];
        Some([0, 1, 2].map(|i| number(&v[i]).unwrap_or(1.0)))
    };
    l.ior = get("KHR_materials_ior", "ior").unwrap_or(l.ior);
    l.specular = get("KHR_materials_specular", "specularFactor").unwrap_or(l.specular);
    l.specular_color =
        rgb("KHR_materials_specular", "specularColorFactor").unwrap_or(l.specular_color);
    l.transmission = get("KHR_materials_transmission", "transmissionFactor").unwrap_or(0.0);
    // Scattering sends the light that enters back out, in its colour.
    if m.extension_value("KHR_materials_scatter").is_some() {
        let strength = get("KHR_materials_scatter", "scatterStrengthFactor").unwrap_or(1.0);
        l.scatter = (l.transmission * strength).clamp(0.0, 1.0);
        l.scatter_color =
            rgb("KHR_materials_scatter", "multiscatterColorFactor").unwrap_or(l.scatter_color);
        l.transmission = 0.0;
    }
    l.thickness = get("KHR_materials_volume", "thicknessFactor").unwrap_or(0.0);
    l.attenuation_color =
        rgb("KHR_materials_volume", "attenuationColor").unwrap_or(l.attenuation_color);
    l.attenuation_distance =
        get("KHR_materials_volume", "attenuationDistance").unwrap_or(f32::INFINITY);
    l.dispersion = get("KHR_materials_dispersion", "dispersion").unwrap_or(0.0);
    l.clearcoat = get("KHR_materials_clearcoat", "clearcoatFactor").unwrap_or(0.0);
    l.clearcoat_roughness =
        get("KHR_materials_clearcoat", "clearcoatRoughnessFactor").unwrap_or(0.0);
    if m.extension_value("KHR_materials_sheen").is_some() {
        l.sheen_color = rgb("KHR_materials_sheen", "sheenColorFactor").unwrap_or([0.0; 3]);
        l.sheen_roughness = get("KHR_materials_sheen", "sheenRoughnessFactor").unwrap_or(0.0);
    }
    l.iridescence = get("KHR_materials_iridescence", "iridescenceFactor").unwrap_or(0.0);
    l.iridescence_ior = get("KHR_materials_iridescence", "iridescenceIor").unwrap_or(1.3);
    l.iridescence_thickness =
        get("KHR_materials_iridescence", "iridescenceThicknessMaximum").unwrap_or(400.0);
    l.anisotropy = get("KHR_materials_anisotropy", "anisotropyStrength").unwrap_or(0.0);
    l.anisotropy_rotation = get("KHR_materials_anisotropy", "anisotropyRotation").unwrap_or(0.0);
    l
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

/// Animation `a`'s node channels and the readable `KHR_animation_pointer`
/// channels `(animation, sampler, index, target)` that belong to it.
fn animation(
    a: &::gltf::Animation,
    buffers: &[::gltf::buffer::Data],
    pointers: &[(usize, usize, usize, Target)],
) -> Animation {
    use ::gltf::animation::Property;
    let mut channels: Vec<AnimationChannel> = a
        .channels()
        .filter_map(|channel| {
            let target = match channel.target().property() {
                Property::Translation => Target::Translation,
                Property::Rotation => Target::Rotation,
                Property::Scale => Target::Scale,
                Property::MorphTargetWeights => Target::Weights,
            };
            keyframes(
                &channel.sampler(),
                buffers,
                channel.target().node().index(),
                target,
            )
        })
        .collect();
    for &(_, sampler, index, target) in pointers.iter().filter(|p| p.0 == a.index()) {
        if let Some(c) = a
            .samplers()
            .nth(sampler)
            .and_then(|s| keyframes(&s, buffers, index, target))
        {
            channels.push(c);
        }
    }
    Animation::new(a.name().unwrap_or(""), channels)
}

/// A sampler's keyframes moving `target` of node, material or light `index`.
fn keyframes(
    sampler: &::gltf::animation::Sampler,
    buffers: &[::gltf::buffer::Data],
    index: usize,
    target: Target,
) -> Option<AnimationChannel> {
    let times: Vec<f32> = accessor::read::<1>(&sampler.input(), buffers)?
        .into_iter()
        .map(|[t]| t)
        .collect();
    let output = sampler.output();
    let values: Vec<f32> = match output.dimensions() {
        ::gltf::accessor::Dimensions::Scalar => accessor::read::<1>(&output, buffers)?.concat(),
        ::gltf::accessor::Dimensions::Vec2 => accessor::read::<2>(&output, buffers)?.concat(),
        ::gltf::accessor::Dimensions::Vec3 => accessor::read::<3>(&output, buffers)?.concat(),
        ::gltf::accessor::Dimensions::Vec4 => accessor::read::<4>(&output, buffers)?.concat(),
        _ => return None,
    };
    let interpolation = match sampler.interpolation() {
        ::gltf::animation::Interpolation::Step => Interpolation::Step,
        ::gltf::animation::Interpolation::Linear => Interpolation::Linear,
        ::gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
    };
    let per_key = if interpolation == Interpolation::CubicSpline {
        3
    } else {
        1
    };
    // Morph weights pack one value per target into each keyframe.
    let width = (values.len() / (times.len() * per_key).max(1)).max(1);
    Some(AnimationChannel::flat(
        index,
        target,
        interpolation,
        times,
        values,
        width,
    ))
}

/// The lights `KHR_lights_punctual` defines.
fn lights(document: &::gltf::Document) -> Vec<ModelLight> {
    let Some(list) = document
        .extension_value("KHR_lights_punctual")
        .and_then(|v| v.get("lights"))
        .and_then(::gltf::json::Value::as_array)
    else {
        return Vec::new();
    };
    list.iter()
        .map(|l| {
            let kind = match l["type"].as_str() {
                Some("directional") => LightKind::Directional,
                Some("spot") => LightKind::Spot {
                    inner: number(&l["spot"]["innerConeAngle"]).unwrap_or(0.0),
                    outer: number(&l["spot"]["outerConeAngle"])
                        .unwrap_or(std::f32::consts::FRAC_PI_4),
                },
                _ => LightKind::Point,
            };
            let color = l["color"]
                .as_array()
                .filter(|c| c.len() == 3)
                .map_or([1.0; 3], |c| {
                    [0, 1, 2].map(|i| number(&c[i]).unwrap_or(1.0))
                });
            ModelLight::new(l["name"].as_str().unwrap_or(""), kind)
                .with_color(color, number(&l["intensity"]).unwrap_or(1.0))
                .with_range(number(&l["range"]))
        })
        .collect()
}

/// `(node, light)` for each node that places a light.
fn light_nodes(document: &::gltf::Document) -> Vec<(usize, usize)> {
    document
        .nodes()
        .filter_map(|n| {
            let light = n
                .extension_value("KHR_lights_punctual")?
                .get("light")
                .and_then(serde_json_index)?;
            Some((n.index(), light))
        })
        .collect()
}

/// The cameras nodes place, in node order.
fn cameras(document: &::gltf::Document) -> Vec<ModelCamera> {
    document
        .nodes()
        .filter_map(|n| {
            let camera = n.camera()?;
            let projection = match camera.projection() {
                ::gltf::camera::Projection::Perspective(p) => Projection::Perspective {
                    yfov: p.yfov(),
                    aspect: p.aspect_ratio(),
                    znear: p.znear(),
                    zfar: p.zfar(),
                },
                ::gltf::camera::Projection::Orthographic(o) => Projection::Orthographic {
                    xmag: o.xmag(),
                    ymag: o.ymag(),
                    znear: o.znear(),
                    zfar: o.zfar(),
                },
            };
            Some(ModelCamera::new(
                camera.name().unwrap_or(""),
                projection,
                n.index(),
            ))
        })
        .collect()
}

#[cfg(test)]
#[path = "gltf_tests.rs"]
mod tests;
