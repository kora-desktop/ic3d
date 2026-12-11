//! Cameras a file places in its scene.

use glam::Mat4;

/// How a camera projects the scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Projection {
    /// Perspective with a vertical field of view of `yfov` radians.
    Perspective {
        /// Vertical field of view, radians.
        yfov: f32,
        /// Width over height, when the file fixes it.
        aspect: Option<f32>,
        /// The near plane.
        znear: f32,
        /// The far plane; none for an infinite projection.
        zfar: Option<f32>,
    },
    /// Parallel projection showing `xmag` by `ymag` either side of centre.
    Orthographic {
        /// Half the width shown.
        xmag: f32,
        /// Half the height shown.
        ymag: f32,
        /// The near plane.
        znear: f32,
        /// The far plane.
        zfar: f32,
    },
}

/// A camera on a node of the model, looking down the node's -Z.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelCamera {
    name: String,
    projection: Projection,
    node: usize,
}

impl ModelCamera {
    /// A camera named `name` on node `node`.
    #[must_use]
    pub fn new(name: impl Into<String>, projection: Projection, node: usize) -> Self {
        Self {
            name: name.into(),
            projection,
            node,
        }
    }

    /// The name the file gives it, which may be empty.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// How it projects.
    #[must_use]
    pub fn projection(&self) -> Projection {
        self.projection
    }

    /// The node it sits on.
    #[must_use]
    pub fn node(&self) -> usize {
        self.node
    }

    /// The projection matrix for a picture `aspect` wide per unit of height,
    /// with depth from 0 to 1. A perspective camera keeps its vertical field
    /// of view at any aspect; an orthographic one keeps its height.
    #[must_use]
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        match self.projection {
            Projection::Perspective {
                yfov, znear, zfar, ..
            } => {
                let znear = znear.max(1e-6);
                match zfar.filter(|f| *f > znear) {
                    Some(zfar) => Mat4::perspective_rh(yfov, aspect, znear, zfar),
                    None => Mat4::perspective_infinite_rh(yfov, aspect, znear),
                }
            }
            Projection::Orthographic {
                ymag, znear, zfar, ..
            } => {
                let x = ymag * aspect;
                Mat4::orthographic_rh(-x, x, -ymag, ymag, znear, zfar)
            }
        }
    }
}

#[cfg(test)]
#[path = "camera_tests.rs"]
mod tests;
