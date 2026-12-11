//! Lights a file places in its scene (`KHR_lights_punctual`).

use super::animation::LightProperty;
use glam::Vec3;

/// The shape of a light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightKind {
    /// Parallel rays along the node's -Z, like the sun.
    Directional,
    /// Light from one point in every direction.
    Point,
    /// A cone along the node's -Z: full inside `inner`, none past `outer`
    /// (radians from the axis).
    Spot {
        /// Where the light starts to fall off.
        inner: f32,
        /// Where it ends.
        outer: f32,
    },
}

/// A light the file defines.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelLight {
    name: String,
    kind: LightKind,
    color: [f32; 3],
    intensity: f32,
    range: Option<f32>,
}

impl ModelLight {
    /// A white light of brightness 1 with no range limit.
    #[must_use]
    pub fn new(name: impl Into<String>, kind: LightKind) -> Self {
        Self {
            name: name.into(),
            kind,
            color: [1.0; 3],
            intensity: 1.0,
            range: None,
        }
    }

    /// The same light in linear RGB `color` at `intensity`: lux for a
    /// directional light, candela for the others.
    #[must_use]
    pub fn with_color(mut self, color: [f32; 3], intensity: f32) -> Self {
        self.color = color;
        self.intensity = intensity;
        self
    }

    /// The same light reaching only `range` from its node.
    #[must_use]
    pub fn with_range(mut self, range: Option<f32>) -> Self {
        self.range = range.filter(|r| *r > 0.0);
        self
    }

    /// The name the file gives it, which may be empty.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Its shape.
    #[must_use]
    pub fn kind(&self) -> LightKind {
        self.kind
    }

    /// Linear RGB colour.
    #[must_use]
    pub fn color(&self) -> [f32; 3] {
        self.color
    }

    /// Brightness: lux for a directional light, candela for the others.
    #[must_use]
    pub fn intensity(&self) -> f32 {
        self.intensity
    }

    /// How far it reaches, when limited.
    #[must_use]
    pub fn range(&self) -> Option<f32> {
        self.range
    }

    /// The light received at `distance` along a ray at `angle` radians from
    /// a spot's axis, as a fraction of its intensity.
    #[must_use]
    pub fn falloff(&self, distance: f32, angle_cos: f32) -> f32 {
        let mut f = match self.kind {
            LightKind::Directional => return 1.0,
            LightKind::Point | LightKind::Spot { .. } => 1.0 / distance.max(1e-4).powi(2),
        };
        if let Some(range) = self.range {
            f *= (1.0 - (distance / range).powi(4)).clamp(0.0, 1.0);
        }
        if let LightKind::Spot { inner, outer } = self.kind {
            let (ci, co) = (inner.cos(), outer.cos());
            let t = ((angle_cos - co) / (ci - co).max(1e-4)).clamp(0.0, 1.0);
            f *= t * t;
        }
        f
    }

    /// The same light with `property` set to `value`.
    pub(crate) fn animate(&mut self, property: LightProperty, value: &[f32]) {
        let v = |i: usize| value.get(i).copied().unwrap_or(0.0);
        match property {
            LightProperty::Color => self.color = [v(0), v(1), v(2)],
            LightProperty::Intensity => self.intensity = v(0),
            LightProperty::Range => self.range = Some(v(0)).filter(|r| *r > 0.0),
            LightProperty::InnerCone | LightProperty::OuterCone => {
                if let LightKind::Spot { inner, outer } = &mut self.kind {
                    if property == LightProperty::InnerCone {
                        *inner = v(0);
                    } else {
                        *outer = v(0);
                    }
                }
            }
        }
    }
}

/// A light where a node puts it, at a moment of an animation.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedLight {
    /// The light, with any animated values applied.
    pub light: ModelLight,
    /// Where it is, in the model's space.
    pub position: Vec3,
    /// Where it points (the node's -Z), in the model's space.
    pub direction: Vec3,
}

#[cfg(test)]
#[path = "light_tests.rs"]
mod tests;
