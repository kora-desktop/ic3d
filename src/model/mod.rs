//! 3D model files read into meshes: glTF and GLB, OBJ, STL and PLY.
//!
//! A [`Model`] is a list of [`ModelPart`]s, each a [`Mesh`] in its node's own
//! space with a material, and the node tree that places them. glTF animations
//! move the nodes; [`Model::part_transforms`] gives every part's matrix at a
//! moment of one. Materials carry their textures, vertex colours, emissive
//! light and alpha; [`raster`] draws them all. A drawer that shows one colour
//! per part uses [`ModelMaterial::base_color`], which folds in the texture's
//! average.

mod accessor;
mod animation;
mod base64;
mod bounds;
mod camera;
mod compressed;
mod error;
mod format;
mod gltf;
mod gpu;
mod gpu_raster;
mod indexed;
mod light;
mod obj;
mod picture;
mod ply;
mod ply_binary;
mod pointer;
mod pose;
pub mod raster;
mod scenes;
mod shading;
mod skin;
mod stl;
mod texture;

pub use animation::{
    Animation, AnimationChannel, Interpolation, LightProperty, MaterialProperty, Target,
    TextureSlot,
};
pub use bounds::Aabb;
pub use camera::{ModelCamera, Projection};
pub use error::LoadError;
pub use format::Format;
pub use gpu_raster::GpuRaster;
pub use light::{LightKind, ModelLight, PlacedLight};
pub use picture::{ModelImage, Wrap};
pub use shading::MaterialLayers;
pub use skin::{ModelSkin, PartMorph, PartSkin};
pub use texture::{AlphaMode, ModelTexture};

use crate::mesh::Mesh;
use crate::pipeline::gpu_types::Vertex;
use glam::{Mat4, Quat, Vec3};
use std::path::Path;
use std::sync::Arc;

/// A surface's colour and how it shines.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelMaterial {
    name: String,
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    base_color_factor: [f32; 4],
    base_color_texture: Option<ModelTexture>,
    emissive: [f32; 3],
    emissive_strength: f32,
    emissive_texture: Option<ModelTexture>,
    normal_texture: Option<(ModelTexture, f32)>,
    alpha_mode: AlphaMode,
    double_sided: bool,
    unlit: bool,
    occlusion_strength: f32,
    textures: [Option<ModelTexture>; TextureSlot::EXTRA],
    layers: MaterialLayers,
}

impl ModelMaterial {
    /// A material named `name` of `base_color` (linear RGBA).
    #[must_use]
    pub fn new(name: impl Into<String>, base_color: [f32; 4]) -> Self {
        Self {
            name: name.into(),
            base_color,
            metallic: 0.0,
            roughness: 0.6,
            base_color_factor: base_color,
            base_color_texture: None,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            emissive_texture: None,
            normal_texture: None,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            unlit: false,
            occlusion_strength: 1.0,
            textures: [None; TextureSlot::EXTRA],
            layers: MaterialLayers::default(),
        }
    }

    /// Multiply the base colour by `texture`, whose mean colour is `average`
    /// (linear RGBA), for drawers that show one colour.
    #[must_use]
    pub fn with_base_color_texture(mut self, texture: ModelTexture, average: [f32; 4]) -> Self {
        for (c, a) in self.base_color.iter_mut().zip(average) {
            *c *= a;
        }
        self.base_color_texture = Some(texture);
        self
    }

    /// Show `rgba` (linear) where one colour stands for the whole surface,
    /// such as the average of its vertex colours, without changing what
    /// [`raster`] multiplies.
    #[must_use]
    pub fn with_flat_color(mut self, rgba: [f32; 4]) -> Self {
        self.base_color = rgba;
        self
    }

    /// Light the surface gives off (linear RGB, may pass 1), times `texture`.
    #[must_use]
    pub fn with_emissive(mut self, emissive: [f32; 3], texture: Option<ModelTexture>) -> Self {
        self.emissive = emissive;
        self.emissive_texture = texture;
        self
    }

    /// The same material reading `texture` for `slot`: metallic-roughness,
    /// occlusion or an extension layer's. Base colour, emissive and normal
    /// textures have their own builders.
    #[must_use]
    pub fn with_texture(mut self, slot: TextureSlot, texture: ModelTexture) -> Self {
        if let Some(i) = slot.extra() {
            self.textures[i] = Some(texture);
        }
        self
    }

    /// The texture `slot` reads, if any.
    #[must_use]
    pub fn texture(&self, slot: TextureSlot) -> Option<ModelTexture> {
        match slot {
            TextureSlot::BaseColor => self.base_color_texture,
            TextureSlot::Emissive => self.emissive_texture,
            TextureSlot::Normal => self.normal_texture.map(|(t, _)| t),
            other => other.extra().and_then(|i| self.textures[i]),
        }
    }

    /// How strongly the occlusion texture darkens, 0 to 1.
    #[must_use]
    pub fn with_occlusion_strength(mut self, strength: f32) -> Self {
        self.occlusion_strength = strength;
        self
    }

    /// The occlusion texture's strength.
    #[must_use]
    pub fn occlusion_strength(&self) -> f32 {
        self.occlusion_strength
    }

    /// The same material with the extension layers `layers`.
    #[must_use]
    pub fn with_layers(mut self, layers: MaterialLayers) -> Self {
        self.layers = layers;
        self
    }

    /// The extension layers: transmission, volume, clearcoat, sheen and the rest.
    #[must_use]
    pub fn layers(&self) -> MaterialLayers {
        self.layers
    }

    /// Multiply the emitted light by `strength`
    /// (`KHR_materials_emissive_strength`).
    #[must_use]
    pub fn with_emissive_strength(mut self, strength: f32) -> Self {
        self.emissive_strength = strength;
        self
    }

    /// Bend the lighting by a tangent-space normal map, its X and Y
    /// multiplied by `scale`.
    #[must_use]
    pub fn with_normal_texture(mut self, texture: ModelTexture, scale: f32) -> Self {
        self.normal_texture = Some((texture, scale));
        self
    }

    /// The normal map and its scale.
    #[must_use]
    pub fn normal_texture(&self) -> Option<(ModelTexture, f32)> {
        self.normal_texture
    }

    /// How alpha is used.
    #[must_use]
    pub fn with_alpha_mode(mut self, mode: AlphaMode) -> Self {
        self.alpha_mode = mode;
        self
    }

    /// Whether the back of the surface shows.
    #[must_use]
    pub fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// Whether the colour is shown as it is, without lighting.
    #[must_use]
    pub fn with_unlit(mut self, unlit: bool) -> Self {
        self.unlit = unlit;
        self
    }

    /// The base colour before any texture, linear RGBA.
    #[must_use]
    pub fn base_color_factor(&self) -> [f32; 4] {
        self.base_color_factor
    }

    /// The base colour texture.
    #[must_use]
    pub fn base_color_texture(&self) -> Option<ModelTexture> {
        self.base_color_texture
    }

    /// Emitted light, linear RGB.
    #[must_use]
    pub fn emissive(&self) -> [f32; 3] {
        self.emissive.map(|c| c * self.emissive_strength)
    }

    /// The emissive texture.
    #[must_use]
    pub fn emissive_texture(&self) -> Option<ModelTexture> {
        self.emissive_texture
    }

    /// How alpha is used.
    #[must_use]
    pub fn alpha_mode(&self) -> AlphaMode {
        self.alpha_mode
    }

    /// Whether the back of the surface shows.
    #[must_use]
    pub fn double_sided(&self) -> bool {
        self.double_sided
    }

    /// Whether lighting is skipped.
    #[must_use]
    pub fn unlit(&self) -> bool {
        self.unlit
    }

    /// Set how metallic (0 to 1) and how rough (0 to 1) the surface is.
    #[must_use]
    pub fn with_finish(mut self, metallic: f32, roughness: f32) -> Self {
        self.metallic = metallic.clamp(0.0, 1.0);
        self.roughness = roughness.clamp(0.0, 1.0);
        self
    }

    /// The name the file gives it, which may be empty.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Linear RGBA: the base colour times its texture's average.
    #[must_use]
    pub fn base_color(&self) -> [f32; 4] {
        self.base_color
    }

    /// 0 for a dielectric, 1 for a metal.
    #[must_use]
    pub fn metallic(&self) -> f32 {
        self.metallic
    }

    /// 0 for a mirror, 1 for chalk.
    #[must_use]
    pub fn roughness(&self) -> f32 {
        self.roughness
    }

    /// The `[r, g, b, shininess]` the default Blinn-Phong shader reads from
    /// [`InstanceData::material`](crate::InstanceData).
    #[must_use]
    pub fn to_instance_material(&self) -> [f32; 4] {
        let [r, g, b, _] = self.base_color;
        let smooth = 1.0 - self.roughness;
        [r, g, b, 2.0 + smooth * smooth * 254.0]
    }
}

impl Default for ModelMaterial {
    fn default() -> Self {
        Self::new("", [0.8, 0.8, 0.8, 1.0])
    }
}

/// A node of the model's tree: a transform relative to its parent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelNode {
    parent: Option<usize>,
    translation: Vec3,
    rotation: Quat,
    scale: Vec3,
    visible: bool,
}

impl ModelNode {
    /// A node under `parent` at the given translation, rotation and scale.
    #[must_use]
    pub fn new(parent: Option<usize>, translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            parent,
            translation,
            rotation,
            scale,
            visible: true,
        }
    }

    /// The same node shown or hidden with everything under it
    /// (`KHR_node_visibility`).
    #[must_use]
    pub fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Whether it shows at rest, before its parents are counted.
    #[must_use]
    pub fn visible(&self) -> bool {
        self.visible
    }

    /// The parent node's index, if any.
    #[must_use]
    pub fn parent(&self) -> Option<usize> {
        self.parent
    }

    /// The transform relative to the parent.
    #[must_use]
    pub fn local(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

/// One drawable piece: a mesh, its material and the node that places it.
#[derive(Debug, Clone)]
pub struct ModelPart {
    mesh: Mesh,
    material: Option<usize>,
    node: Option<usize>,
    source_vertices: usize,
    colors: Option<Arc<[[f32; 4]]>>,
    texcoords: Vec<Arc<[[f32; 2]]>>,
    skin: Option<PartSkin>,
    skin_index: Option<usize>,
    morph: Option<PartMorph>,
    instance: Mat4,
}

impl ModelPart {
    /// A part drawing `mesh` with `material`, placed by `node` (the model's
    /// origin when `None`). `source_vertices` is how many distinct vertices
    /// the file gave it, before triangles were split apart.
    #[must_use]
    pub fn new(
        mesh: Mesh,
        material: Option<usize>,
        node: Option<usize>,
        source_vertices: usize,
    ) -> Self {
        Self {
            mesh,
            material,
            node,
            source_vertices,
            colors: None,
            texcoords: Vec::new(),
            skin: None,
            skin_index: None,
            morph: None,
            instance: Mat4::IDENTITY,
        }
    }

    /// The same part drawn at `instance` within its node: one of the
    /// copies a file asks for with GPU instancing.
    #[must_use]
    pub fn with_instance(mut self, instance: Mat4) -> Self {
        self.instance = instance;
        self
    }

    /// The same part with each drawn vertex's linear RGBA colour.
    #[must_use]
    pub fn with_colors(mut self, colors: Vec<[f32; 4]>) -> Self {
        self.colors = (colors.len() == self.mesh.vertex_count() as usize).then(|| colors.into());
        self
    }

    /// The same part with UV sets 0, 1, ..., one UV per drawn vertex each.
    #[must_use]
    pub fn with_texcoords(mut self, sets: Vec<Arc<[[f32; 2]]>>) -> Self {
        let n = self.mesh.vertex_count() as usize;
        self.texcoords = sets.into_iter().take_while(|s| s.len() == n).collect();
        self
    }

    /// The same part bent by its joints' weights.
    #[must_use]
    pub fn with_skin(mut self, skin: PartSkin) -> Self {
        self.skin = Some(skin);
        self
    }

    /// The same part bent by skin `index` of [`Model::skins`].
    #[must_use]
    pub fn with_skin_index(mut self, index: usize) -> Self {
        self.skin_index = Some(index);
        self
    }

    /// The same part with morph targets.
    #[must_use]
    pub fn with_morph(mut self, morph: PartMorph) -> Self {
        self.morph = Some(morph);
        self
    }

    pub(crate) fn placed(mut self, material: Option<usize>, node: Option<usize>) -> Self {
        self.material = material;
        self.node = node;
        self
    }

    /// Each drawn vertex's colour, when the file gives them.
    #[must_use]
    pub fn colors(&self) -> Option<&[[f32; 4]]> {
        self.colors.as_deref()
    }

    /// UV set `set`, one per drawn vertex.
    #[must_use]
    pub fn texcoords(&self, set: usize) -> Option<&[[f32; 2]]> {
        self.texcoords.get(set).map(|s| &s[..])
    }

    /// The joint weights, when the part has a skin.
    #[must_use]
    pub fn skin(&self) -> Option<&PartSkin> {
        self.skin.as_ref()
    }

    /// The morph targets.
    #[must_use]
    pub fn morph(&self) -> Option<&PartMorph> {
        self.morph.as_ref()
    }

    /// The triangles, in the node's space.
    #[must_use]
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// The material's index in [`Model::materials`].
    #[must_use]
    pub fn material(&self) -> Option<usize> {
        self.material
    }

    /// The node's index in [`Model::nodes`].
    #[must_use]
    pub fn node(&self) -> Option<usize> {
        self.node
    }

    /// Distinct vertices in the file.
    #[must_use]
    pub fn source_vertices(&self) -> usize {
        self.source_vertices
    }
}

/// Counts a viewer shows about a model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelStats {
    /// Distinct vertices in the file.
    pub vertices: usize,
    /// Triangles drawn.
    pub triangles: usize,
    /// Materials the file defines.
    pub materials: usize,
    /// Animations the file holds.
    pub animations: usize,
    /// Width, height and depth of the model at rest, in the file's units.
    pub size: Vec3,
}

/// A 3D model read from a file.
#[derive(Debug, Clone)]
pub struct Model {
    format: Format,
    parts: Vec<ModelPart>,
    nodes: Vec<ModelNode>,
    materials: Vec<ModelMaterial>,
    animations: Vec<Animation>,
    bounds: Aabb,
    unsupported: Vec<String>,
    missing: Vec<String>,
    images: Vec<ModelImage>,
    skins: Vec<ModelSkin>,
    lights: Vec<ModelLight>,
    light_nodes: Vec<(usize, usize)>,
    cameras: Vec<ModelCamera>,
    scenes: Vec<String>,
    scene: Option<usize>,
}

impl Model {
    /// A model of `parts` placed by `nodes`. The bounds are measured here.
    #[must_use]
    pub fn new(
        format: Format,
        parts: Vec<ModelPart>,
        nodes: Vec<ModelNode>,
        materials: Vec<ModelMaterial>,
        animations: Vec<Animation>,
    ) -> Self {
        let mut model = Self {
            format,
            parts,
            nodes,
            materials,
            animations,
            bounds: Aabb::empty(),
            unsupported: Vec::new(),
            missing: Vec::new(),
            images: Vec::new(),
            skins: Vec::new(),
            lights: Vec::new(),
            light_nodes: Vec::new(),
            cameras: Vec::new(),
            scenes: Vec::new(),
            scene: None,
        };
        model.bounds = model.measure(&model.part_transforms(None));
        model
    }

    /// Read the file at `path`, by its extension.
    ///
    /// # Errors
    ///
    /// When the extension is not a model format, the file cannot be read, or
    /// its contents are not a model of that format.
    pub fn load(path: &Path) -> Result<Self, LoadError> {
        Self::load_with(path, &mut |_| {})
    }

    /// [`Self::load`], calling `progress` with the share done (0 to 1) as it reads.
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn load_with(path: &Path, progress: &mut dyn FnMut(f32)) -> Result<Self, LoadError> {
        let format = Format::of_path(path).ok_or(LoadError::UnknownFormat)?;
        let bytes = std::fs::read(path).map_err(|e| LoadError::Io(e.to_string()))?;
        progress(0.1);
        Self::from_bytes_with(&bytes, format, path.parent(), None, progress)
    }

    /// Read a model from `bytes` in `format`. Files it names (a glTF's buffers,
    /// an OBJ's materials) are read from `base`; without one they are missing.
    ///
    /// # Errors
    ///
    /// When the contents are not a model of that format.
    pub fn from_bytes(
        bytes: &[u8],
        format: Format,
        base: Option<&Path>,
    ) -> Result<Self, LoadError> {
        Self::from_bytes_with(bytes, format, base, None, &mut |_| {})
    }

    /// [`Self::from_bytes`] of scene `scene` of a glTF file (`None` for its
    /// default), calling `progress` with the share done (0 to 1) as it reads.
    /// For a model whose bytes are not at a path that says its format, or not
    /// in the folder of the files it names.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`].
    pub fn from_bytes_with(
        bytes: &[u8],
        format: Format,
        base: Option<&Path>,
        scene: Option<usize>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Self, LoadError> {
        let model = match format {
            Format::Gltf | Format::Glb => gltf::read(bytes, format, base, scene, progress)?,
            Format::Obj => obj::read(bytes, base)?,
            Format::Stl => stl::read(bytes)?,
            Format::Ply => ply::read(bytes)?,
        };
        progress(1.0);
        if model.parts.iter().all(|p| p.mesh.vertex_count() == 0) {
            return Err(LoadError::Empty);
        }
        Ok(model)
    }

    /// The format it was read from.
    #[must_use]
    pub fn format(&self) -> Format {
        self.format
    }

    /// The drawable pieces.
    #[must_use]
    pub fn parts(&self) -> &[ModelPart] {
        &self.parts
    }

    /// The node tree.
    #[must_use]
    pub fn nodes(&self) -> &[ModelNode] {
        &self.nodes
    }

    /// The materials parts refer to.
    #[must_use]
    pub fn materials(&self) -> &[ModelMaterial] {
        &self.materials
    }

    /// The material of `part`, or the default grey.
    #[must_use]
    pub fn material_of(&self, part: &ModelPart) -> ModelMaterial {
        part.material
            .and_then(|i| self.materials.get(i))
            .cloned()
            .unwrap_or_default()
    }

    /// The animations, in file order.
    #[must_use]
    pub fn animations(&self) -> &[Animation] {
        &self.animations
    }

    /// What the file uses that is not drawn, in a few words each, such as
    /// "morph targets". Empty when everything in it is shown.
    #[must_use]
    pub fn unsupported(&self) -> Vec<String> {
        self.unsupported.clone()
    }

    /// The files the model names that could not be read beside it, such as a
    /// texture or an OBJ's `.mtl`; what they dress is drawn plain.
    #[must_use]
    pub fn missing(&self) -> &[String] {
        &self.missing
    }

    /// The same model with the images its materials' textures point at.
    #[must_use]
    pub fn with_images(mut self, images: Vec<ModelImage>) -> Self {
        self.images = images;
        self
    }

    /// The same model with the skins its parts point at, measured again
    /// with them bending the parts.
    #[must_use]
    pub fn with_skins(mut self, skins: Vec<ModelSkin>) -> Self {
        self.skins = skins;
        self.bounds = self.measure(&self.part_transforms(None));
        self
    }

    /// The images textures read.
    #[must_use]
    pub fn images(&self) -> &[ModelImage] {
        &self.images
    }

    /// The skins.
    #[must_use]
    pub fn skins(&self) -> &[ModelSkin] {
        &self.skins
    }

    /// Part `index` bent by its skin and morph targets, at rest or `pose`
    /// seconds into an animation, in the model's space (draw it without the
    /// part's transform). `None` when the part does not bend.
    #[must_use]
    pub fn posed_mesh(&self, index: usize, pose: Option<(usize, f32)>) -> Option<Mesh> {
        let part = self.parts.get(index)?;
        let skin = part
            .skin
            .as_ref()
            .zip(part.skin_index.and_then(|i| self.skins.get(i)));
        let weights = self.morph_weights(index, pose);
        let morph = part
            .morph
            .as_ref()
            .filter(|_| weights.iter().any(|&w| w != 0.0));
        if skin.is_none() && morph.is_none() {
            return None;
        }
        let world = self.node_worlds(pose);
        let place = part
            .node
            .and_then(|n| world.get(n).copied())
            .unwrap_or(Mat4::IDENTITY)
            * part.instance;
        let joints: Vec<Mat4> = skin.map_or_else(Vec::new, |(_, s)| {
            s.joints()
                .iter()
                .enumerate()
                .map(|(i, &node)| {
                    world.get(node).copied().unwrap_or(Mat4::IDENTITY) * s.inverse_bind(i)
                })
                .collect()
        });
        let vertices = part
            .mesh
            .vertices()
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let pos = morph.map_or(v.pos, |m| m.apply(i, v.pos, &weights));
                let matrix = match skin.and_then(|(p, _)| p.influence(i)) {
                    Some((js, ws)) => {
                        let total: f32 = ws.iter().sum();
                        let mut m = Mat4::ZERO;
                        for (j, w) in js.iter().zip(ws) {
                            m += joints
                                .get(usize::from(*j))
                                .copied()
                                .unwrap_or(Mat4::IDENTITY)
                                * w;
                        }
                        if total > 1e-6 {
                            m * (1.0 / total)
                        } else {
                            place
                        }
                    }
                    None => place,
                };
                let normal = matrix
                    .transform_vector3(Vec3::from(v.normal))
                    .normalize_or_zero();
                Vertex {
                    pos: matrix.transform_point3(Vec3::from(pos)).to_array(),
                    normal: normal.to_array(),
                    uv: v.uv,
                }
            })
            .collect();
        Some(Mesh::custom(vertices, part.mesh.label()))
    }

    pub(crate) fn with_missing(mut self, missing: Vec<String>) -> Self {
        self.missing = missing;
        self
    }

    /// The same model, noting what the file uses that is not drawn.
    #[must_use]
    pub fn with_unsupported(mut self, unsupported: Vec<String>) -> Self {
        self.unsupported = unsupported;
        self
    }

    /// The box around the model at rest.
    #[must_use]
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// What a viewer lists about the model.
    #[must_use]
    pub fn stats(&self) -> ModelStats {
        ModelStats {
            vertices: self.parts.iter().map(|p| p.source_vertices).sum(),
            triangles: self
                .parts
                .iter()
                .map(|p| p.mesh.vertex_count() as usize / 3)
                .sum(),
            materials: self.materials.len(),
            animations: self.animations.len(),
            size: self.bounds.size(),
        }
    }

    /// The same model with every mesh's UVs replaced by barycentric
    /// coordinates ([`Mesh::with_barycentric_uv`]), for drawing edges.
    #[must_use]
    pub fn with_barycentric_uv(mut self) -> Self {
        for part in &mut self.parts {
            part.mesh = part.mesh.with_barycentric_uv();
        }
        self
    }

    /// Every part's model matrix, in part order: at rest, or `pose` seconds
    /// into animation `index`.
    #[must_use]
    pub fn part_transforms(&self, pose: Option<(usize, f32)>) -> Vec<Mat4> {
        let world = self.node_worlds(pose);
        self.parts
            .iter()
            .map(|p| {
                p.node
                    .and_then(|n| world.get(n).copied())
                    .unwrap_or(Mat4::IDENTITY)
                    * p.instance
            })
            .collect()
    }

    /// Every node's matrix in the model's space.
    fn node_worlds(&self, pose: Option<(usize, f32)>) -> Vec<Mat4> {
        let mut locals: Vec<(Vec3, Quat, Vec3)> = self
            .nodes
            .iter()
            .map(|n| (n.translation, n.rotation, n.scale))
            .collect();
        if let Some(animation) = pose.and_then(|(i, t)| self.animations.get(i).map(|a| (a, t))) {
            animation.0.apply(animation.1, &mut locals);
        }
        let mut world: Vec<Option<Mat4>> = vec![None; self.nodes.len()];
        for i in 0..self.nodes.len() {
            self.world_of(i, &locals, &mut world, 0);
        }
        world
            .into_iter()
            .map(|m| m.unwrap_or(Mat4::IDENTITY))
            .collect()
    }

    fn world_of(
        &self,
        index: usize,
        locals: &[(Vec3, Quat, Vec3)],
        world: &mut [Option<Mat4>],
        depth: usize,
    ) -> Mat4 {
        if let Some(m) = world[index] {
            return m;
        }
        let (t, r, s) = locals[index];
        let local = Mat4::from_scale_rotation_translation(s, r, t);
        // A cycle in a broken file stops at the depth of the tree.
        let parent = match self.nodes[index].parent {
            Some(p) if p < self.nodes.len() && depth < self.nodes.len() => {
                self.world_of(p, locals, world, depth + 1)
            }
            _ => Mat4::IDENTITY,
        };
        let m = parent * local;
        world[index] = Some(m);
        m
    }

    /// The box around every part placed by `transforms`.
    #[must_use]
    pub fn measure(&self, transforms: &[Mat4]) -> Aabb {
        let mut bounds = Aabb::empty();
        let visible = self.part_visibility(None);
        for (index, (part, m)) in self.parts.iter().zip(transforms).enumerate() {
            if !visible[index] {
                continue;
            }
            let mut local = Aabb::empty();
            if let Some(posed) = self.posed_mesh(index, None) {
                for v in posed.vertices() {
                    local.include(Vec3::from(v.pos));
                }
                bounds.union(&local);
                continue;
            }
            for v in part.mesh.vertices() {
                local.include(Vec3::from(v.pos));
            }
            bounds.union(&local.transformed(*m));
        }
        bounds
    }
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
