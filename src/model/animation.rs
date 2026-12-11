//! Keyframe animation: node transforms, morph weights and visibility, and
//! the material and light values `KHR_animation_pointer` moves.

use glam::{Quat, Vec3, Vec4};

/// How values between two keyframes are found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    /// Hold each keyframe until the next.
    Step,
    /// Straight lines; rotations take the shortest arc.
    Linear,
    /// Hermite curves through each keyframe, with in and out tangents.
    CubicSpline,
}

/// Which texture of a material a [`MaterialProperty`] names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureSlot {
    /// The base colour texture.
    BaseColor,
    /// The emissive texture.
    Emissive,
    /// The normal map.
    Normal,
    /// Metallic in blue and roughness in green.
    MetallicRoughness,
    /// Ambient occlusion in red.
    Occlusion,
    /// Transmission strength in red.
    Transmission,
    /// Clearcoat strength in red.
    Clearcoat,
    /// Sheen colour in RGB.
    SheenColor,
}

impl TextureSlot {
    /// How many slots [`TextureSlot::extra`] numbers.
    pub(crate) const EXTRA: usize = 5;

    /// The index among the slots past base colour, emissive and normal.
    pub(crate) fn extra(self) -> Option<usize> {
        match self {
            Self::BaseColor | Self::Emissive | Self::Normal => None,
            Self::MetallicRoughness => Some(0),
            Self::Occlusion => Some(1),
            Self::Transmission => Some(2),
            Self::Clearcoat => Some(3),
            Self::SheenColor => Some(4),
        }
    }
}

/// A material value an animation can move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialProperty {
    /// The base colour factor, linear RGBA.
    BaseColor,
    /// The metallic factor.
    Metallic,
    /// The roughness factor.
    Roughness,
    /// The emissive factor, linear RGB, before its strength.
    Emissive,
    /// `KHR_materials_emissive_strength`.
    EmissiveStrength,
    /// The alpha cutoff of a masked material.
    AlphaCutoff,
    /// `KHR_materials_transmission` factor.
    Transmission,
    /// `KHR_materials_clearcoat` factor.
    Clearcoat,
    /// The clearcoat's roughness.
    ClearcoatRoughness,
    /// `KHR_materials_sheen` colour.
    SheenColor,
    /// The sheen's roughness.
    SheenRoughness,
    /// `KHR_materials_ior`.
    Ior,
    /// `KHR_materials_volume` thickness.
    Thickness,
    /// The volume's attenuation colour.
    AttenuationColor,
    /// The volume's attenuation distance.
    AttenuationDistance,
    /// `KHR_materials_iridescence` factor.
    Iridescence,
    /// `KHR_materials_specular` factor.
    Specular,
    /// `KHR_materials_specular` colour.
    SpecularColor,
    /// `KHR_materials_anisotropy` strength.
    Anisotropy,
    /// A texture's UV offset.
    TextureOffset(TextureSlot),
    /// A texture's UV rotation, radians.
    TextureRotation(TextureSlot),
    /// A texture's UV scale.
    TextureScale(TextureSlot),
}

/// A punctual light value an animation can move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightProperty {
    /// Linear RGB colour.
    Color,
    /// Brightness.
    Intensity,
    /// How far it reaches; 0 for no limit.
    Range,
    /// A spot light's inner cone angle, radians.
    InnerCone,
    /// A spot light's outer cone angle, radians.
    OuterCone,
}

/// What a channel moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// The node's translation, `[x, y, z]`.
    Translation,
    /// The node's rotation, a quaternion `[x, y, z, w]`.
    Rotation,
    /// The node's scale, `[x, y, z]`.
    Scale,
    /// The node's morph target weights, one value per target.
    Weights,
    /// Whether the node and everything under it shows: 1 or 0.
    Visible,
    /// A value of the material the channel's index names.
    Material(MaterialProperty),
    /// A value of the light the channel's index names.
    Light(LightProperty),
}

/// One property's keyframes.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationChannel {
    node: usize,
    target: Target,
    interpolation: Interpolation,
    times: Vec<f32>,
    values: Vec<f32>,
    width: usize,
}

impl AnimationChannel {
    /// Keyframes at `times` (seconds, rising) moving `target` of `node`. For
    /// [`Interpolation::CubicSpline`], `values` holds an in-tangent, a value
    /// and an out-tangent for each time; otherwise one value each.
    #[must_use]
    pub fn new(
        node: usize,
        target: Target,
        interpolation: Interpolation,
        times: Vec<f32>,
        values: Vec<Vec4>,
    ) -> Self {
        let width = match target {
            Target::Rotation => 4,
            _ => 3,
        };
        let flat = values
            .iter()
            .flat_map(|v| v.to_array().into_iter().take(width))
            .collect();
        Self::flat(node, target, interpolation, times, flat, width)
    }

    /// Keyframes of `width` numbers each, packed one after another in
    /// `values`, moving `target` of the node, material or light `index`.
    #[must_use]
    pub fn flat(
        index: usize,
        target: Target,
        interpolation: Interpolation,
        times: Vec<f32>,
        values: Vec<f32>,
        width: usize,
    ) -> Self {
        Self {
            node: index,
            target,
            interpolation,
            times,
            values,
            width: width.max(1),
        }
    }

    /// The node it moves, or the material or light for those targets.
    #[must_use]
    pub fn node(&self) -> usize {
        self.node
    }

    /// What it moves.
    #[must_use]
    pub fn target(&self) -> Target {
        self.target
    }

    fn last_time(&self) -> f32 {
        self.times.last().copied().unwrap_or(0.0)
    }

    /// The `width` numbers at `time`, held at the first and last keyframes
    /// outside them.
    pub(crate) fn sample(&self, time: f32) -> Option<Vec<f32>> {
        let w = self.width;
        let per_key = if self.interpolation == Interpolation::CubicSpline {
            3
        } else {
            1
        };
        let keys = self.times.len().min(self.values.len() / (per_key * w));
        if keys == 0 {
            return None;
        }
        let slot = |k: usize, part: usize| &self.values[(k * per_key + part) * w..][..w];
        let value = |k: usize| slot(k, per_key / 2);
        if keys == 1 || time <= self.times[0] {
            return Some(value(0).to_vec());
        }
        if time >= self.times[keys - 1] {
            return Some(value(keys - 1).to_vec());
        }
        let next = self.times[..keys].partition_point(|&t| t <= time);
        let prev = next - 1;
        let span = self.times[next] - self.times[prev];
        let s = if span > 0.0 {
            (time - self.times[prev]) / span
        } else {
            0.0
        };
        let (a, b) = (value(prev), value(next));
        Some(match self.interpolation {
            Interpolation::Step => a.to_vec(),
            Interpolation::Linear if self.target == Target::Rotation && w == 4 => {
                let a = Quat::from_slice(a).normalize();
                let b = Quat::from_slice(b).normalize();
                a.slerp(b, s).to_array().to_vec()
            }
            Interpolation::Linear => a.iter().zip(b).map(|(a, b)| a + (b - a) * s).collect(),
            Interpolation::CubicSpline => {
                let (out_tangent, in_tangent) = (slot(prev, 2), slot(next, 0));
                let (s2, s3) = (s * s, s * s * s);
                (0..w)
                    .map(|i| {
                        a[i] * (2.0 * s3 - 3.0 * s2 + 1.0)
                            + out_tangent[i] * span * (s3 - 2.0 * s2 + s)
                            + b[i] * (-2.0 * s3 + 3.0 * s2)
                            + in_tangent[i] * span * (s3 - s2)
                    })
                    .collect()
            }
        })
    }
}

/// A named animation: channels that play together.
#[derive(Debug, Clone, PartialEq)]
pub struct Animation {
    name: String,
    duration: f32,
    channels: Vec<AnimationChannel>,
}

impl Animation {
    /// An animation as long as its longest channel.
    #[must_use]
    pub fn new(name: impl Into<String>, channels: Vec<AnimationChannel>) -> Self {
        let duration = channels
            .iter()
            .map(AnimationChannel::last_time)
            .fold(0.0, f32::max);
        Self {
            name: name.into(),
            duration,
            channels,
        }
    }

    /// The name the file gives it, which may be empty.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Seconds from the first keyframe to the last.
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.duration
    }

    /// The channels.
    #[must_use]
    pub fn channels(&self) -> &[AnimationChannel] {
        &self.channels
    }

    /// Move the nodes' `(translation, rotation, scale)` to `time` seconds in.
    pub(crate) fn apply(&self, time: f32, locals: &mut [(Vec3, Quat, Vec3)]) {
        for (channel, v) in self.values(time) {
            let Some(local) = locals.get_mut(channel.node) else {
                continue;
            };
            let v3 = || Vec3::new(v[0], v[1], v.get(2).copied().unwrap_or(0.0));
            match channel.target {
                Target::Translation if v.len() >= 3 => local.0 = v3(),
                Target::Rotation if v.len() >= 4 => local.1 = Quat::from_slice(&v).normalize(),
                Target::Scale if v.len() >= 3 => local.2 = v3(),
                _ => {}
            }
        }
    }

    /// Every channel with its value at `time` seconds in.
    pub(crate) fn values(&self, time: f32) -> impl Iterator<Item = (&AnimationChannel, Vec<f32>)> {
        self.channels
            .iter()
            .filter_map(move |c| c.sample(time).map(|v| (c, v)))
    }
}

#[cfg(test)]
#[path = "animation_tests.rs"]
mod tests;
