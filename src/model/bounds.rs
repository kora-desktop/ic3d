//! Axis-aligned bounding box.

use glam::{Mat4, Vec3};

/// An axis-aligned box. An empty box holds no point and has no size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    /// A box holding nothing yet.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    /// The box from `min` to `max`.
    #[must_use]
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Whether the box holds no point.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    /// Grow to hold `point`. Points that are not finite are ignored.
    pub fn include(&mut self, point: Vec3) {
        if !point.is_finite() {
            return;
        }
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }

    /// Grow to hold `other`.
    pub fn union(&mut self, other: &Aabb) {
        if other.is_empty() {
            return;
        }
        self.include(other.min);
        self.include(other.max);
    }

    /// The box holding this one's eight corners moved by `matrix`.
    #[must_use]
    pub fn transformed(&self, matrix: Mat4) -> Self {
        let mut out = Self::empty();
        if self.is_empty() {
            return out;
        }
        for i in 0..8 {
            let corner = Vec3::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            );
            out.include(matrix.transform_point3(corner));
        }
        out
    }

    /// The lowest corner.
    #[must_use]
    pub fn min(&self) -> Vec3 {
        self.min
    }

    /// The highest corner.
    #[must_use]
    pub fn max(&self) -> Vec3 {
        self.max
    }

    /// The middle of the box, or the origin when it is empty.
    #[must_use]
    pub fn center(&self) -> Vec3 {
        if self.is_empty() {
            return Vec3::ZERO;
        }
        (self.min + self.max) * 0.5
    }

    /// Width, height and depth, or zero when it is empty.
    #[must_use]
    pub fn size(&self) -> Vec3 {
        if self.is_empty() {
            return Vec3::ZERO;
        }
        self.max - self.min
    }

    /// The radius of the sphere around [`Self::center`] that holds the box.
    #[must_use]
    pub fn radius(&self) -> f32 {
        self.size().length() * 0.5
    }
}

impl Default for Aabb {
    fn default() -> Self {
        Self::empty()
    }
}

#[cfg(test)]
#[path = "bounds_tests.rs"]
mod tests;
