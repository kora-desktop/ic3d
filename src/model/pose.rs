//! A model at a moment of one of its animations: morph weights, which parts
//! show, material and light values, and where the lights and cameras are.

use super::animation::{MaterialProperty, Target, TextureSlot};
use super::{Model, ModelCamera, ModelLight, ModelMaterial, PlacedLight};
use glam::{Mat4, Vec3};

impl Model {
    /// The same model with the lights the file defines, and `(node, light)`
    /// for each node that places one.
    #[must_use]
    pub fn with_lights(mut self, lights: Vec<ModelLight>, placed: Vec<(usize, usize)>) -> Self {
        self.lights = lights;
        self.light_nodes = placed;
        self
    }

    /// The same model with the cameras the file places.
    #[must_use]
    pub fn with_cameras(mut self, cameras: Vec<ModelCamera>) -> Self {
        self.cameras = cameras;
        self
    }

    /// The lights the file defines, as they are at rest.
    #[must_use]
    pub fn lights(&self) -> &[ModelLight] {
        &self.lights
    }

    /// The cameras the file places, in node order.
    #[must_use]
    pub fn cameras(&self) -> &[ModelCamera] {
        &self.cameras
    }

    /// Every placed and visible light at rest, or `pose` seconds into an
    /// animation, with its animated values.
    #[must_use]
    pub fn placed_lights(&self, pose: Option<(usize, f32)>) -> Vec<PlacedLight> {
        let mut lights = self.lights.clone();
        for (channel, value) in self.channel_values(pose) {
            if let (Target::Light(property), Some(light)) =
                (channel.target(), lights.get_mut(channel.node()))
            {
                light.animate(property, &value);
            }
        }
        let world = self.node_worlds(pose);
        let visible = self.node_visibility(pose);
        self.light_nodes
            .iter()
            .filter(|(node, _)| visible.get(*node).copied().unwrap_or(true))
            .filter_map(|&(node, light)| {
                let m = world.get(node).copied().unwrap_or(Mat4::IDENTITY);
                Some(PlacedLight {
                    light: lights.get(light)?.clone(),
                    position: m.transform_point3(Vec3::ZERO),
                    direction: m.transform_vector3(Vec3::NEG_Z).normalize_or(Vec3::NEG_Z),
                })
            })
            .collect()
    }

    /// Camera `index`'s view matrix (model space to the camera's) at rest or
    /// `pose` seconds into an animation.
    #[must_use]
    pub fn camera_view(&self, index: usize, pose: Option<(usize, f32)>) -> Option<Mat4> {
        let camera = self.cameras.get(index)?;
        let world = self.node_worlds(pose).get(camera.node()).copied()?;
        // A camera ignores its node's scale.
        let (_, rotation, translation) = world.to_scale_rotation_translation();
        Some(Mat4::from_rotation_translation(rotation, translation).inverse())
    }

    /// Every material at rest or `pose` seconds into an animation, in file
    /// order.
    #[must_use]
    pub fn materials_at(&self, pose: Option<(usize, f32)>) -> Vec<ModelMaterial> {
        let mut materials = self.materials.clone();
        for (channel, value) in self.channel_values(pose) {
            if let (Target::Material(property), Some(material)) =
                (channel.target(), materials.get_mut(channel.node()))
            {
                material.animate(property, &value);
            }
        }
        materials
    }

    /// Whether each part shows, in part order, at rest or `pose` seconds
    /// into an animation.
    #[must_use]
    pub fn part_visibility(&self, pose: Option<(usize, f32)>) -> Vec<bool> {
        let visible = self.node_visibility(pose);
        self.parts
            .iter()
            .map(|p| p.node.and_then(|n| visible.get(n).copied()).unwrap_or(true))
            .collect()
    }

    /// Part `index`'s morph target weights: its node's animated weights, or
    /// the file's.
    pub(crate) fn morph_weights(&self, index: usize, pose: Option<(usize, f32)>) -> Vec<f32> {
        let Some(part) = self.parts.get(index) else {
            return Vec::new();
        };
        let Some(morph) = &part.morph else {
            return Vec::new();
        };
        let mut weights = morph.weights().to_vec();
        for (channel, value) in self.channel_values(pose) {
            if channel.target() == Target::Weights && Some(channel.node()) == part.node {
                for (w, v) in weights.iter_mut().zip(&value) {
                    *w = *v;
                }
            }
        }
        weights
    }

    /// Whether each node shows, counting its parents.
    fn node_visibility(&self, pose: Option<(usize, f32)>) -> Vec<bool> {
        let mut own: Vec<bool> = self.nodes.iter().map(|n| n.visible).collect();
        for (channel, value) in self.channel_values(pose) {
            if let (Target::Visible, Some(v)) = (channel.target(), own.get_mut(channel.node())) {
                *v = value.first().is_some_and(|x| *x > 0.5);
            }
        }
        (0..self.nodes.len())
            .map(|mut i| {
                // A cycle in a broken file stops at the depth of the tree.
                for _ in 0..=self.nodes.len() {
                    if !own[i] {
                        return false;
                    }
                    match self.nodes[i].parent {
                        Some(p) if p < own.len() => i = p,
                        _ => return true,
                    }
                }
                true
            })
            .collect()
    }

    fn channel_values(
        &self,
        pose: Option<(usize, f32)>,
    ) -> Vec<(&super::AnimationChannel, Vec<f32>)> {
        pose.and_then(|(i, t)| self.animations.get(i).map(|a| a.values(t).collect()))
            .unwrap_or_default()
    }
}

impl ModelMaterial {
    /// Set `property` to `value`, as an animation does.
    pub(crate) fn animate(&mut self, property: MaterialProperty, value: &[f32]) {
        let v = |i: usize| value.get(i).copied().unwrap_or(0.0);
        match property {
            MaterialProperty::BaseColor => {
                let rgba = [v(0), v(1), v(2), value.get(3).copied().unwrap_or(1.0)];
                // Keep any texture's average folded into the flat colour.
                for ((flat, was), new) in self
                    .base_color
                    .iter_mut()
                    .zip(self.base_color_factor)
                    .zip(rgba)
                {
                    let scale = if was.abs() > 1e-6 { *flat / was } else { 1.0 };
                    *flat = new * scale;
                }
                self.base_color_factor = rgba;
            }
            MaterialProperty::Transmission => self.layers.transmission = v(0),
            MaterialProperty::Clearcoat => self.layers.clearcoat = v(0),
            MaterialProperty::ClearcoatRoughness => self.layers.clearcoat_roughness = v(0),
            MaterialProperty::SheenColor => self.layers.sheen_color = [v(0), v(1), v(2)],
            MaterialProperty::SheenRoughness => self.layers.sheen_roughness = v(0),
            MaterialProperty::Ior => self.layers.ior = v(0),
            MaterialProperty::Thickness => self.layers.thickness = v(0),
            MaterialProperty::AttenuationColor => {
                self.layers.attenuation_color = [v(0), v(1), v(2)];
            }
            MaterialProperty::AttenuationDistance => self.layers.attenuation_distance = v(0),
            MaterialProperty::Iridescence => self.layers.iridescence = v(0),
            MaterialProperty::Specular => self.layers.specular = v(0),
            MaterialProperty::SpecularColor => self.layers.specular_color = [v(0), v(1), v(2)],
            MaterialProperty::Anisotropy => self.layers.anisotropy = v(0),
            MaterialProperty::Metallic => self.metallic = v(0),
            MaterialProperty::Roughness => self.roughness = v(0),
            MaterialProperty::Emissive => self.emissive = [v(0), v(1), v(2)],
            MaterialProperty::EmissiveStrength => self.emissive_strength = v(0),
            MaterialProperty::AlphaCutoff => {
                if let super::AlphaMode::Mask(_) = self.alpha_mode {
                    self.alpha_mode = super::AlphaMode::Mask(v(0));
                }
            }
            MaterialProperty::TextureOffset(slot)
            | MaterialProperty::TextureRotation(slot)
            | MaterialProperty::TextureScale(slot) => {
                let texture = match slot {
                    TextureSlot::BaseColor => self.base_color_texture.as_mut(),
                    TextureSlot::Emissive => self.emissive_texture.as_mut(),
                    TextureSlot::Normal => self.normal_texture.as_mut().map(|(t, _)| t),
                    other => other.extra().and_then(|i| self.textures[i].as_mut()),
                };
                let Some(texture) = texture else {
                    return;
                };
                let (mut offset, mut rotation, mut scale) = texture.transform();
                match property {
                    MaterialProperty::TextureOffset(_) => offset = [v(0), v(1)],
                    MaterialProperty::TextureRotation(_) => rotation = v(0),
                    _ => scale = [v(0), v(1)],
                }
                *texture = texture.with_transform(offset, rotation, scale);
            }
        }
    }
}

#[cfg(test)]
#[path = "pose_tests.rs"]
mod tests;
