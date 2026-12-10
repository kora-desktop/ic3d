//! Keyframe animation of node translation, rotation and scale.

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

/// What a channel moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// The node's translation, `[x, y, z, _]`.
    Translation,
    /// The node's rotation, a quaternion `[x, y, z, w]`.
    Rotation,
    /// The node's scale, `[x, y, z, _]`.
    Scale,
}

/// One node property's keyframes.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationChannel {
    node: usize,
    target: Target,
    interpolation: Interpolation,
    times: Vec<f32>,
    values: Vec<Vec4>,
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
        Self {
            node,
            target,
            interpolation,
            times,
            values,
        }
    }

    /// The node it moves.
    #[must_use]
    pub fn node(&self) -> usize {
        self.node
    }

    fn last_time(&self) -> f32 {
        self.times.last().copied().unwrap_or(0.0)
    }

    /// The value at `time`, held at the first and last keyframes outside them.
    fn sample(&self, time: f32) -> Option<Vec4> {
        let per_key = if self.interpolation == Interpolation::CubicSpline {
            3
        } else {
            1
        };
        let keys = self.times.len().min(self.values.len() / per_key);
        if keys == 0 {
            return None;
        }
        let value = |k: usize| self.values[k * per_key + per_key / 2];
        if keys == 1 || time <= self.times[0] {
            return Some(value(0));
        }
        if time >= self.times[keys - 1] {
            return Some(value(keys - 1));
        }
        let next = self.times[..keys].partition_point(|&t| t <= time);
        let prev = next - 1;
        let span = self.times[next] - self.times[prev];
        let s = if span > 0.0 {
            (time - self.times[prev]) / span
        } else {
            0.0
        };
        Some(match self.interpolation {
            Interpolation::Step => value(prev),
            Interpolation::Linear if self.target == Target::Rotation => {
                let a = Quat::from_vec4(value(prev)).normalize();
                let b = Quat::from_vec4(value(next)).normalize();
                Vec4::from(a.slerp(b, s))
            }
            Interpolation::Linear => value(prev).lerp(value(next), s),
            Interpolation::CubicSpline => {
                let out_tangent = self.values[prev * 3 + 2] * span;
                let in_tangent = self.values[next * 3] * span;
                let (s2, s3) = (s * s, s * s * s);
                value(prev) * (2.0 * s3 - 3.0 * s2 + 1.0)
                    + out_tangent * (s3 - 2.0 * s2 + s)
                    + value(next) * (-2.0 * s3 + 3.0 * s2)
                    + in_tangent * (s3 - s2)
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
        for channel in &self.channels {
            let (Some(local), Some(v)) = (locals.get_mut(channel.node), channel.sample(time))
            else {
                continue;
            };
            match channel.target {
                Target::Translation => local.0 = v.truncate(),
                Target::Rotation => local.1 = Quat::from_vec4(v).normalize(),
                Target::Scale => local.2 = v.truncate(),
            }
        }
    }
}

#[cfg(test)]
#[path = "animation_tests.rs"]
mod tests;
