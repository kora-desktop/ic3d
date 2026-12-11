//! Texture mips streamed coarse to fine under a GPU memory budget.
//!
//! A [`StreamedTexture`] starts with only its small mips on the GPU. Each
//! frame the caller says how large the texture appears on screen
//! ([`StreamedTexture::request`]); [`stream_textures`] then uploads one finer
//! mip at a time to the textures that most need it, within a per-frame upload
//! cap and a total budget, and drops spare detail from textures no longer in
//! view. A texture whose view changed must be bound again.

use iced::wgpu;
use std::sync::Arc;

/// Mips no larger than this many texels across are uploaded up front.
pub const TAIL_TEXELS: u32 = 64;

/// How much texture memory streaming may keep and upload per frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureBudget {
    resident_bytes: u64,
    upload_bytes: u64,
}

impl TextureBudget {
    /// A budget of `resident_bytes` on the GPU and `upload_bytes` per frame.
    #[must_use]
    pub fn new(resident_bytes: u64, upload_bytes: u64) -> Self {
        Self {
            resident_bytes,
            upload_bytes: upload_bytes.max(1),
        }
    }

    /// Bytes the streamed textures may keep on the GPU.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
}

impl Default for TextureBudget {
    /// 256 MiB resident and 16 MiB per frame, sized for an integrated GPU
    /// that shares its memory with meshes and the desktop.
    fn default() -> Self {
        Self::new(256 << 20, 16 << 20)
    }
}

/// What one [`stream_textures`] call did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextureStats {
    /// Bytes the textures keep on the GPU afterwards.
    pub resident_bytes: u64,
    /// Bytes uploaded this call.
    pub uploaded_bytes: u64,
    /// Textures still coarser than their view needs.
    pub pending: usize,
    /// Indices of the textures whose [`StreamedTexture::view`] changed.
    pub changed: Vec<usize>,
}

/// An RGBA8 texture whose finest mips are uploaded only when the view needs
/// them.
#[derive(Debug)]
pub struct StreamedTexture {
    /// The full mip chain, finest first, each tightly packed RGBA rows.
    levels: Arc<[Vec<u8>]>,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    label: String,
    /// The finest mip on the GPU, which is the base of `texture`.
    resident: u32,
    /// The finest mip the view needs, set by [`Self::request`].
    wanted: Option<u32>,
    pixels: f32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl StreamedTexture {
    /// Upload the mips of `levels` no larger than [`TAIL_TEXELS`] across.
    /// `levels` holds the chain of a `width` × `height` image, finest first;
    /// `srgb` says whether its colours are sRGB-encoded.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        levels: Arc<[Vec<u8>]>,
        (width, height): (u32, u32),
        srgb: bool,
        label: &str,
    ) -> Self {
        let format = if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let count = (levels.len() as u32).max(1);
        let resident = (0..count)
            .find(|&l| (width >> l).max(height >> l) <= TAIL_TEXELS)
            .unwrap_or(count - 1);
        let (texture, view) = allocate(
            device,
            queue,
            &levels,
            (width, height),
            format,
            resident,
            label,
        );
        Self {
            levels,
            width,
            height,
            format,
            label: label.to_owned(),
            resident,
            wanted: None,
            pixels: 0.0,
            texture,
            view,
        }
    }

    /// The view to bind: the resident mips, finest first.
    #[must_use]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// The finest mip on the GPU, 0 being full size.
    #[must_use]
    pub fn resident_level(&self) -> u32 {
        self.resident
    }

    /// How many mips the full image has.
    #[must_use]
    pub fn level_count(&self) -> u32 {
        self.levels.len() as u32
    }

    /// Bytes on the GPU now.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        chain_bytes(&self.levels, self.resident)
    }

    /// Note that a surface using this texture covers about `pixels` across
    /// on screen this frame. The largest request since the last
    /// [`stream_textures`] wins; a texture nobody requests may lose detail.
    pub fn request(&mut self, pixels: f32) {
        if pixels.is_nan() || pixels <= self.pixels {
            return;
        }
        self.pixels = pixels;
        self.wanted = Some(wanted_level(
            self.width.max(self.height),
            pixels,
            self.level_count(),
        ));
    }

    /// The finest mip worth keeping: the requested one, or the small tail.
    fn target(&self) -> u32 {
        let tail = (0..self.level_count())
            .find(|&l| (self.width >> l).max(self.height >> l) <= TAIL_TEXELS)
            .unwrap_or(self.level_count() - 1);
        self.wanted.map_or(tail, |w| w.min(tail))
    }

    fn set_resident(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, level: u32) -> u64 {
        let (texture, view) = allocate(
            device,
            queue,
            &self.levels,
            (self.width, self.height),
            self.format,
            level,
            &self.label,
        );
        self.texture = texture;
        self.view = view;
        self.resident = level;
        chain_bytes(&self.levels, level)
    }
}

/// The mip whose texels match `pixels` across, for an image `size` texels
/// across with `count` mips.
fn wanted_level(size: u32, pixels: f32, count: u32) -> u32 {
    let ratio = size as f32 / pixels;
    if ratio <= 1.0 {
        return 0;
    }
    (ratio.log2().floor() as u32).min(count.saturating_sub(1))
}

/// Bytes of the mips from `level` to the smallest.
fn chain_bytes(levels: &[Vec<u8>], level: u32) -> u64 {
    levels
        .iter()
        .skip(level as usize)
        .map(|l| l.len() as u64)
        .sum()
}

/// A texture holding mips `base..` of `levels`, with every one written.
fn allocate(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    levels: &[Vec<u8>],
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
    base: u32,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let (w, h) = ((width >> base).max(1), (height >> base).max(1));
    let count = (levels.len() as u32).saturating_sub(base).max(1);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let (mut lw, mut lh) = (w, h);
    for (mip, pixels) in levels.iter().skip(base as usize).enumerate() {
        if pixels.len() == lw as usize * lh as usize * 4 {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(lw * 4),
                    rows_per_image: Some(lh),
                },
                wgpu::Extent3d {
                    width: lw,
                    height: lh,
                    depth_or_array_layers: 1,
                },
            );
        }
        lw = (lw / 2).max(1);
        lh = (lh / 2).max(1);
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// One texture as [`plan`] sees it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Slot {
    pub resident: u32,
    pub target: u32,
    pub pixels: f32,
}

/// The finest mip each texture keeps after this frame: spare detail dropped
/// first, then one finer mip each for the largest on screen, while the
/// budget and the upload cap allow (at least one upload a frame).
/// `bytes(i, level)` is texture `i`'s size from `level` down.
pub(crate) fn plan(
    slots: &[Slot],
    bytes: impl Fn(usize, u32) -> u64,
    budget: &TextureBudget,
) -> Vec<u32> {
    let mut next: Vec<u32> = slots.iter().map(|s| s.resident.max(s.target)).collect();
    let mut total: u64 = next.iter().enumerate().map(|(i, &l)| bytes(i, l)).sum();
    let mut order: Vec<usize> = (0..slots.len())
        .filter(|&i| next[i] > slots[i].target)
        .collect();
    order.sort_by(|&a, &b| slots[b].pixels.total_cmp(&slots[a].pixels));
    let mut uploaded = 0_u64;
    for i in order {
        let finer = next[i] - 1;
        let cost = bytes(i, finer);
        let grows = cost - bytes(i, next[i]);
        if total + grows > budget.resident_bytes {
            continue;
        }
        if uploaded > 0 && uploaded + cost > budget.upload_bytes {
            break;
        }
        next[i] = finer;
        total += grows;
        uploaded += cost;
    }
    next
}

/// Stream the mips the `textures` were requested at since the last call.
pub fn stream_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    textures: &mut [&mut StreamedTexture],
    budget: &TextureBudget,
) -> TextureStats {
    let slots: Vec<Slot> = textures
        .iter()
        .map(|t| Slot {
            resident: t.resident,
            target: t.target(),
            pixels: t.pixels,
        })
        .collect();
    let next = plan(&slots, |i, l| chain_bytes(&textures[i].levels, l), budget);
    let mut stats = TextureStats::default();
    for (i, (texture, level)) in textures.iter_mut().zip(next).enumerate() {
        if level != texture.resident {
            stats.uploaded_bytes += texture.set_resident(device, queue, level);
            stats.changed.push(i);
        }
        if texture.resident > slots[i].target {
            stats.pending += 1;
        }
        stats.resident_bytes += texture.resident_bytes();
        texture.pixels = 0.0;
        texture.wanted = None;
    }
    stats
}

#[cfg(test)]
#[path = "texture_stream_tests.rs"]
mod tests;
