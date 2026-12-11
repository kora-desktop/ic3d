//! A material's use of an image: which UV set, how it repeats and moves.

use super::picture::Wrap;
use glam::{Mat3, Vec2};

/// A texture a material reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelTexture {
    image: usize,
    texcoord: usize,
    wrap: [Wrap; 2],
    transform: Mat3,
    offset: [f32; 2],
    rotation: f32,
    scale: [f32; 2],
}

impl ModelTexture {
    /// Image `image` of [`Model::images`](super::Model::images), read through
    /// UV set `texcoord`.
    #[must_use]
    pub fn new(image: usize, texcoord: usize) -> Self {
        Self {
            image,
            texcoord,
            wrap: [Wrap::Repeat; 2],
            transform: Mat3::IDENTITY,
            offset: [0.0; 2],
            rotation: 0.0,
            scale: [1.0; 2],
        }
    }

    /// How it repeats across U and V.
    #[must_use]
    pub fn with_wrap(mut self, wrap: [Wrap; 2]) -> Self {
        self.wrap = wrap;
        self
    }

    /// Move, turn and scale the UVs first, as `KHR_texture_transform` does:
    /// scale, then rotate by `rotation` radians, then offset.
    #[must_use]
    pub fn with_transform(mut self, offset: [f32; 2], rotation: f32, scale: [f32; 2]) -> Self {
        let (s, c) = rotation.sin_cos();
        let translate = Mat3::from_translation(Vec2::from(offset));
        let rotate = Mat3::from_cols_array(&[c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]);
        let scale = Vec2::from(scale);
        let scale_matrix = Mat3::from_scale(scale);
        self.transform = translate * rotate * scale_matrix;
        self.offset = offset;
        self.rotation = rotation;
        self.scale = scale.to_array();
        self
    }

    /// The UV transform's `(offset, rotation, scale)`.
    #[must_use]
    pub fn transform(&self) -> ([f32; 2], f32, [f32; 2]) {
        (self.offset, self.rotation, self.scale)
    }

    /// The image's index.
    #[must_use]
    pub fn image(&self) -> usize {
        self.image
    }

    /// The UV set it reads.
    #[must_use]
    pub fn texcoord(&self) -> usize {
        self.texcoord
    }

    /// How it repeats across U and V.
    #[must_use]
    pub fn wrap(&self) -> [Wrap; 2] {
        self.wrap
    }

    /// The UV the image is read at for a vertex's `uv`.
    #[must_use]
    pub fn map(&self, uv: [f32; 2]) -> [f32; 2] {
        self.transform.transform_point2(Vec2::from(uv)).to_array()
    }
}

/// How a material's alpha is used.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum AlphaMode {
    /// Alpha is ignored.
    #[default]
    Opaque,
    /// Pixels under the cutoff are not drawn.
    Mask(f32),
    /// The surface is blended over what is behind it.
    Blend,
}

#[cfg(test)]
#[path = "texture_tests.rs"]
mod tests;
