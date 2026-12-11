//! Skins and morph targets: how a mesh bends with its joints and blends
//! between shapes.

use glam::Mat4;
use std::sync::Arc;

/// A skeleton: the joint nodes and the matrix that takes each from the
/// mesh's bind pose into the joint's space.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSkin {
    joints: Vec<usize>,
    inverse_bind: Vec<Mat4>,
}

impl ModelSkin {
    /// Joints by node index, with their inverse bind matrices (identity
    /// where the file gives none).
    #[must_use]
    pub fn new(joints: Vec<usize>, inverse_bind: Vec<Mat4>) -> Self {
        Self {
            joints,
            inverse_bind,
        }
    }

    /// The joint nodes.
    #[must_use]
    pub fn joints(&self) -> &[usize] {
        &self.joints
    }

    /// Joint `i`'s inverse bind matrix.
    #[must_use]
    pub fn inverse_bind(&self, i: usize) -> Mat4 {
        self.inverse_bind.get(i).copied().unwrap_or(Mat4::IDENTITY)
    }
}

/// Each drawn vertex's four joints (into [`ModelSkin::joints`]) and weights.
#[derive(Debug, Clone, PartialEq)]
pub struct PartSkin {
    joints: Arc<[[u16; 4]]>,
    weights: Arc<[[f32; 4]]>,
}

impl PartSkin {
    /// One entry per drawn vertex in each list.
    #[must_use]
    pub fn new(joints: Vec<[u16; 4]>, weights: Vec<[f32; 4]>) -> Self {
        Self {
            joints: joints.into(),
            weights: weights.into(),
        }
    }

    /// Drawn vertex `i`'s joints and weights.
    #[must_use]
    pub fn influence(&self, i: usize) -> Option<([u16; 4], [f32; 4])> {
        Some((*self.joints.get(i)?, *self.weights.get(i)?))
    }
}

/// Shapes a mesh blends towards: each drawn vertex's offset per target.
#[derive(Debug, Clone, PartialEq)]
pub struct PartMorph {
    targets: Vec<Arc<[[f32; 3]]>>,
    weights: Vec<f32>,
}

impl PartMorph {
    /// Position offsets per target, one per drawn vertex (empty for a target
    /// that does not move positions), all weights 0.
    #[must_use]
    pub fn new(targets: Vec<Vec<[f32; 3]>>) -> Self {
        let weights = vec![0.0; targets.len()];
        Self {
            targets: targets.into_iter().map(Into::into).collect(),
            weights,
        }
    }

    /// The same targets at rest weights `weights`.
    #[must_use]
    pub fn with_weights(mut self, weights: &[f32]) -> Self {
        for (w, v) in self.weights.iter_mut().zip(weights) {
            *w = *v;
        }
        self
    }

    /// The rest weights.
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Drawn vertex `i` moved by the targets at `weights`.
    #[must_use]
    pub fn apply(&self, i: usize, pos: [f32; 3], weights: &[f32]) -> [f32; 3] {
        let mut out = pos;
        for (target, &w) in self.targets.iter().zip(weights) {
            if w == 0.0 {
                continue;
            }
            if let Some(d) = target.get(i) {
                for c in 0..3 {
                    out[c] += d[c] * w;
                }
            }
        }
        out
    }
}

#[cfg(test)]
#[path = "skin_tests.rs"]
mod tests;
