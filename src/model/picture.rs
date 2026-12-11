//! A texture's pixels, decoded once and shared by every material using it.

use std::sync::Arc;

/// An 8-bit RGBA picture, sRGB colour with straight alpha.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelImage {
    width: u32,
    height: u32,
    rgba: Arc<[u8]>,
}

/// How a texture repeats past its edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Wrap {
    /// Tile it.
    #[default]
    Repeat,
    /// Tile it, flipping every other copy.
    MirroredRepeat,
    /// Stretch the edge pixels.
    ClampToEdge,
}

/// The KTX2 file identifier.
const KTX2: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

impl ModelImage {
    /// A `width` by `height` picture of straight sRGB `rgba` rows, or `None`
    /// when the bytes do not fill it.
    #[must_use]
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Option<Self> {
        let len = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        (width > 0 && height > 0 && rgba.len() == len).then(|| Self {
            width,
            height,
            rgba: rgba.into(),
        })
    }

    /// One white pixel, holding the place of an image that did not decode.
    pub(crate) fn placeholder() -> Self {
        Self {
            width: 1,
            height: 1,
            rgba: Arc::from(vec![255; 4]),
        }
    }

    /// Decode a PNG, JPEG or WebP file's bytes.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(&KTX2) {
            let texture = basis_transcoder::transcode_ktx2_sync(
                bytes,
                basis_transcoder::TargetFormat::Rgba32,
            )?;
            let level = texture.levels.into_iter().next()?;
            return Self::new(level.width, level.height, level.data);
        }
        let picture = image::load_from_memory(bytes).ok()?.into_rgba8();
        let (w, h) = picture.dimensions();
        Self::new(w, h, picture.into_raw())
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The straight sRGB RGBA rows.
    #[must_use]
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// The bilinear colour at `uv`, as straight 0 to 1 values still in sRGB
    /// (alpha is linear).
    #[must_use]
    pub fn sample(&self, uv: [f32; 2], wrap: [Wrap; 2]) -> [f32; 4] {
        self.filtered(uv, wrap, |v| f32::from(v) / 255.0)
    }

    /// The bilinear colour at `uv` in linear RGB, each texel converted from
    /// sRGB before they are blended, as a GPU's sRGB texture does (alpha is
    /// linear already).
    #[must_use]
    pub fn sample_linear(&self, uv: [f32; 2], wrap: [Wrap; 2]) -> [f32; 4] {
        let alpha = self.sample(uv, wrap)[3];
        let [r, g, b, _] = self.filtered(uv, wrap, |v| srgb_to_linear(f32::from(v) / 255.0));
        [r, g, b, alpha]
    }

    fn filtered(&self, uv: [f32; 2], wrap: [Wrap; 2], texel: impl Fn(u8) -> f32) -> [f32; 4] {
        #[allow(clippy::cast_precision_loss)]
        let (w, h) = (self.width as f32, self.height as f32);
        let x = uv[0] * w - 0.5;
        let y = uv[1] * h - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        #[allow(clippy::cast_possible_truncation)]
        let (x0, y0) = (x0 as i64, y0 as i64);
        let mut out = [0.0_f32; 4];
        for (dx, dy, weight) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let px = wrapped(x0 + dx, self.width, wrap[0]);
            let py = wrapped(y0 + dy, self.height, wrap[1]);
            let i = (py * self.width as usize + px) * 4;
            for (o, &v) in out.iter_mut().zip(&self.rgba[i..i + 4]) {
                *o += texel(v) * weight;
            }
        }
        out
    }

    /// The mean colour, linear RGB and alpha, sampled on a grid.
    #[must_use]
    pub fn average(&self) -> [f32; 4] {
        let pixels = self.rgba.len() / 4;
        let step = (pixels / 4096).max(1);
        let mut sum = [0.0_f64; 4];
        let mut n = 0_u32;
        for px in self.rgba.chunks_exact(4).step_by(step) {
            for c in 0..3 {
                sum[c] += f64::from(srgb_to_linear(f32::from(px[c]) / 255.0));
            }
            sum[3] += f64::from(px[3]) / 255.0;
            n += 1;
        }
        #[allow(clippy::cast_possible_truncation)]
        sum.map(|s| (s / f64::from(n.max(1))) as f32)
    }
}

/// An sRGB channel (0 to 1) as linear light.
#[must_use]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn wrapped(i: i64, size: u32, wrap: Wrap) -> usize {
    let n = i64::from(size);
    let v = match wrap {
        Wrap::Repeat => i.rem_euclid(n),
        Wrap::ClampToEdge => i.clamp(0, n - 1),
        Wrap::MirroredRepeat => {
            let m = i.rem_euclid(2 * n);
            if m < n {
                m
            } else {
                2 * n - 1 - m
            }
        }
    };
    v as usize
}

#[cfg(test)]
#[path = "picture_tests.rs"]
mod tests;
