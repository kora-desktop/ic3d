//! 3D model files read into meshes: glTF and GLB, OBJ, STL and PLY.
//!
//! A [`Model`] is a list of [`ModelPart`]s, each a [`Mesh`] in its node's own
//! space with a material, and the node tree that places them. glTF animations
//! move the nodes; [`Model::part_transforms`] gives every part's matrix at a
//! moment of one. Textures are not drawn: a material's colour is its base
//! colour times the average of its base colour texture.

mod animation;
mod bounds;
mod error;
mod format;
mod gltf;
mod indexed;
mod obj;
mod ply;
pub mod raster;
mod stl;

pub use animation::{Animation, AnimationChannel, Interpolation, Target};
pub use bounds::Aabb;
pub use error::LoadError;
pub use format::Format;

use crate::mesh::Mesh;
use glam::{Mat4, Quat, Vec3};
use std::path::Path;

/// A surface's colour and how it shines.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelMaterial {
    name: String,
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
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
        }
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

    /// Linear RGBA.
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
        }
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
        }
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
        Self::from_bytes_with(&bytes, format, path.parent(), progress)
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
        Self::from_bytes_with(bytes, format, base, &mut |_| {})
    }

    fn from_bytes_with(
        bytes: &[u8],
        format: Format,
        base: Option<&Path>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Self, LoadError> {
        let model = match format {
            Format::Gltf | Format::Glb => gltf::read(bytes, format, base, progress)?,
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
        self.parts
            .iter()
            .map(|p| {
                p.node
                    .and_then(|n| world.get(n).copied().flatten())
                    .unwrap_or(Mat4::IDENTITY)
            })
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
        for (part, m) in self.parts.iter().zip(transforms) {
            let mut local = Aabb::empty();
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
