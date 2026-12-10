//! Orbit camera — circles a target, as a model viewer turns, pans and zooms.

use super::{Camera, PerspectiveCamera};
use glam::{Mat4, Vec3};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

/// How close to straight up or down the camera may look, so its up vector
/// never lines up with the view direction.
const PITCH_LIMIT: f32 = FRAC_PI_2 - 0.001;

/// Room around a framed sphere, as a share of the view.
const FIT_MARGIN: f32 = 1.15;

/// One of the six axis views a model viewer offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewDirection {
    /// Looking down -Z, from +Z.
    Front,
    /// Looking down +Z, from -Z.
    Back,
    /// Looking down +X, from -X.
    Left,
    /// Looking down -X, from +X.
    Right,
    /// Looking down -Y, from +Y.
    Top,
    /// Looking down +Y, from -Y.
    Bottom,
}

/// A perspective camera on a sphere around a target point.
///
/// `yaw` turns around the world Y axis (0 looks from +Z), `pitch` raises the
/// eye above the target's horizon, and `distance` is the sphere's radius. The
/// framed `radius` is the size of what is looked at; it sets the clip planes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera {
    target: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
    radius: f32,
    fov_y: f32,
}

impl OrbitCamera {
    /// A camera 5 units from the origin, a little above and to the right.
    #[must_use]
    pub fn new() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: FRAC_PI_4,
            pitch: 0.5,
            distance: 5.0,
            radius: 1.0,
            fov_y: FRAC_PI_4,
        }
    }

    /// Set the vertical field of view in radians.
    #[must_use]
    pub fn fov(mut self, fov_y: f32) -> Self {
        self.fov_y = fov_y.clamp(0.01, 3.0);
        self
    }

    /// Keep the angles and move so a sphere at `center` of `radius` fills the view.
    #[must_use]
    pub fn framing(mut self, center: Vec3, radius: f32) -> Self {
        let radius = if radius.is_finite() && radius > 0.0 {
            radius
        } else {
            1.0
        };
        self.target = center;
        self.radius = radius;
        self.distance = radius * FIT_MARGIN / (self.fov_y * 0.5).sin();
        self
    }

    /// Turn to look along one of the axes, keeping the target and distance.
    #[must_use]
    pub fn looking(mut self, view: ViewDirection) -> Self {
        let (yaw, pitch) = match view {
            ViewDirection::Front => (0.0, 0.0),
            ViewDirection::Back => (std::f32::consts::PI, 0.0),
            ViewDirection::Left => (-FRAC_PI_2, 0.0),
            ViewDirection::Right => (FRAC_PI_2, 0.0),
            ViewDirection::Top => (0.0, PITCH_LIMIT),
            ViewDirection::Bottom => (0.0, -PITCH_LIMIT),
        };
        self.yaw = yaw;
        self.pitch = pitch;
        self
    }

    /// Turn around the target by `yaw` and `pitch` radians. Pitch stops short
    /// of straight up and down.
    pub fn orbit(&mut self, yaw: f32, pitch: f32) {
        self.yaw = (self.yaw + yaw).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + pitch).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    /// Slide the target across the view by a drag of `dx`, `dy` pixels in a
    /// viewport `height` pixels tall, so the point under the pointer follows it.
    pub fn pan(&mut self, dx: f32, dy: f32, height: f32) {
        if height <= 0.0 {
            return;
        }
        let world_per_pixel = 2.0 * self.distance * (self.fov_y * 0.5).tan() / height;
        let forward = (self.target - self.eye()).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        self.target += (-dx * right + dy * up) * world_per_pixel;
    }

    /// Move toward the target by `factor` (below 1 is closer), within a range
    /// that keeps the framed radius from filling or vanishing from the view.
    pub fn zoom(&mut self, factor: f32) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let min = self.radius * 0.02;
        let max = self.radius * 200.0;
        self.distance = (self.distance * factor).clamp(min, max);
    }

    /// The point the camera looks at.
    #[must_use]
    pub fn target(&self) -> Vec3 {
        self.target
    }

    /// The distance from the eye to the target.
    #[must_use]
    pub fn distance(&self) -> f32 {
        self.distance
    }

    /// The turn around the Y axis, in radians.
    #[must_use]
    pub fn yaw(&self) -> f32 {
        self.yaw
    }

    /// The angle above the target's horizon, in radians.
    #[must_use]
    pub fn pitch(&self) -> f32 {
        self.pitch
    }

    /// Where the eye is.
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        let offset = Vec3::new(sin_yaw * cos_pitch, sin_pitch, cos_yaw * cos_pitch);
        self.target + offset * self.distance
    }

    /// The near and far clip planes: as tight around the framed sphere as the
    /// eye allows, for depth precision.
    #[must_use]
    pub fn clip(&self) -> (f32, f32) {
        let far = self.distance + self.radius * 4.0;
        let near = (self.distance - self.radius * 4.0).max(far * 0.0005);
        (near, far)
    }

    /// The perspective camera this orbit is now, for a viewport of `aspect`.
    #[must_use]
    pub fn camera(&self, aspect: f32) -> PerspectiveCamera {
        let (near, far) = self.clip();
        PerspectiveCamera::new()
            .position(self.eye())
            .target(self.target)
            .fov(self.fov_y)
            .aspect(if aspect > 0.0 { aspect } else { 1.0 })
            .clip(near, far)
    }

    /// The view-projection matrix for a viewport of `aspect`.
    #[must_use]
    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        self.camera(aspect).view_projection()
    }
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "orbit_tests.rs"]
mod tests;
