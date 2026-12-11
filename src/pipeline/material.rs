//! Surface materials drawn on the GPU: a base colour, an optional base colour
//! texture, alpha cut-out and double-sided faces. Bound at `@group(2)`.

use iced::wgpu;
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// An sRGB RGBA8 image with its mip chain, built when it is made (off the
/// render thread, where a viewer reads its model).
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialTexture {
    /// Mip levels, full size first, each tightly packed RGBA rows.
    levels: Arc<[Vec<u8>]>,
    width: u32,
    height: u32,
    repeat: [bool; 2],
}

impl MaterialTexture {
    /// An image of `width` × `height` straight sRGB RGBA pixels. A buffer of
    /// the wrong size gives a 1 × 1 white image.
    #[must_use]
    pub fn new(rgba: Vec<u8>, width: u32, height: u32) -> Self {
        let (rgba, width, height) =
            if width == 0 || height == 0 || rgba.len() != width as usize * height as usize * 4 {
                (vec![255; 4], 1, 1)
            } else {
                (rgba, width, height)
            };
        let mut levels = vec![rgba];
        let (mut w, mut h) = (width, height);
        while w > 1 || h > 1 {
            let next = halve(levels.last().map_or(&[][..], Vec::as_slice), w, h);
            w = (w / 2).max(1);
            h = (h / 2).max(1);
            levels.push(next);
        }
        Self {
            levels: levels.into(),
            width,
            height,
            repeat: [true, true],
        }
    }

    /// Whether it repeats across U and V (true) or stops at its edge.
    #[must_use]
    pub fn with_repeat(mut self, u: bool, v: bool) -> Self {
        self.repeat = [u, v];
        self
    }

    /// Width and height of the full-size level.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// How many mip levels it has.
    #[must_use]
    pub fn level_count(&self) -> u32 {
        self.levels.len() as u32
    }
}

/// The next mip level: each 2 × 2 block averaged (one row or column at an
/// odd edge is dropped, as the GPU's own size rule does).
fn halve(src: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    let (sw, sh) = (width as usize, height as usize);
    let mut out = Vec::with_capacity(w as usize * h as usize * 4);
    for y in 0..h as usize {
        for x in 0..w as usize {
            for c in 0..4 {
                let mut sum = 0_u32;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let sx = (x * 2 + dx).min(sw - 1);
                    let sy = (y * 2 + dy).min(sh - 1);
                    sum += u32::from(src[(sy * sw + sx) * 4 + c]);
                }
                #[allow(clippy::cast_possible_truncation)]
                out.push(((sum + 2) / 4) as u8);
            }
        }
    }
    out
}

/// How a surface is drawn. The defaults are an opaque, one-sided, rough
/// white dielectric.
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    base_color: [f32; 4],
    base_color_texture: Option<MaterialTexture>,
    alpha_cutoff: Option<f32>,
    double_sided: bool,
    /// `[metallic, roughness, transmission, ior]`.
    finish: [f32; 4],
    emissive: [f32; 3],
    /// `[clearcoat, clearcoat roughness, sheen roughness, specular]`.
    coat: [f32; 4],
    /// Sheen colour and iridescence.
    sheen: [f32; 4],
}

impl Default for Material {
    fn default() -> Self {
        Self {
            base_color: [1.0; 4],
            base_color_texture: None,
            alpha_cutoff: None,
            double_sided: false,
            finish: [0.0, 1.0, 0.0, 1.5],
            emissive: [0.0; 3],
            coat: [0.0, 0.0, 0.0, 1.0],
            sheen: [0.0; 4],
        }
    }
}

impl Material {
    /// A material of `base_color` (linear RGBA).
    #[must_use]
    pub fn new(base_color: [f32; 4]) -> Self {
        Self {
            base_color,
            ..Self::default()
        }
    }

    /// Multiply the base colour by `texture`, read at the vertices' UVs.
    #[must_use]
    pub fn with_base_color_texture(mut self, texture: MaterialTexture) -> Self {
        self.base_color_texture = Some(texture);
        self
    }

    /// Drop the pixels whose alpha is under `cutoff`, as leaves and fences do.
    #[must_use]
    pub fn with_alpha_cutoff(mut self, cutoff: f32) -> Self {
        self.alpha_cutoff = Some(cutoff);
        self
    }

    /// How metallic (0 to 1) and how rough (0 mirror to 1 matte) it is, for
    /// `material_pbr` in shaders.
    #[must_use]
    pub fn with_finish(mut self, metallic: f32, roughness: f32) -> Self {
        self.finish[0] = metallic.clamp(0.0, 1.0);
        self.finish[1] = roughness.clamp(0.0, 1.0);
        self
    }

    /// Light the surface gives off, linear RGB (may pass 1).
    #[must_use]
    pub fn with_emissive(mut self, emissive: [f32; 3]) -> Self {
        self.emissive = emissive;
        self
    }

    /// Let `transmission` (0 to 1) of the light through, as glass does, with
    /// index of refraction `ior` and dielectric reflection strength `specular`.
    #[must_use]
    pub fn with_transmission(mut self, transmission: f32, ior: f32, specular: f32) -> Self {
        self.finish[2] = transmission.clamp(0.0, 1.0);
        self.finish[3] = ior.max(1.0);
        self.coat[3] = specular.max(0.0);
        self
    }

    /// A clear lacquer of strength `clearcoat` and `roughness` on top.
    #[must_use]
    pub fn with_clearcoat(mut self, clearcoat: f32, roughness: f32) -> Self {
        self.coat[0] = clearcoat.clamp(0.0, 1.0);
        self.coat[1] = roughness.clamp(0.0, 1.0);
        self
    }

    /// A cloth-like sheen of linear RGB `color` and `roughness`, and a
    /// thin-film rainbow of strength `iridescence`.
    #[must_use]
    pub fn with_sheen(mut self, color: [f32; 3], roughness: f32, iridescence: f32) -> Self {
        self.sheen = [color[0], color[1], color[2], iridescence.clamp(0.0, 1.0)];
        self.coat[2] = roughness.clamp(0.0, 1.0);
        self
    }

    /// `(metallic, roughness)`.
    #[must_use]
    pub fn finish(&self) -> (f32, f32) {
        (self.finish[0], self.finish[1])
    }

    /// The emitted light, linear RGB.
    #[must_use]
    pub fn emissive(&self) -> [f32; 3] {
        self.emissive
    }

    /// Draw both sides of each face, not only the front.
    #[must_use]
    pub fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// The base colour factor.
    #[must_use]
    pub fn base_color(&self) -> [f32; 4] {
        self.base_color
    }

    /// The base colour texture, if any.
    #[must_use]
    pub fn base_color_texture(&self) -> Option<&MaterialTexture> {
        self.base_color_texture.as_ref()
    }

    /// The alpha under which pixels are dropped, if any.
    #[must_use]
    pub fn alpha_cutoff(&self) -> Option<f32> {
        self.alpha_cutoff
    }

    /// Whether both sides of each face are drawn.
    #[must_use]
    pub fn double_sided(&self) -> bool {
        self.double_sided
    }

    fn uniforms(&self) -> MaterialUniforms {
        MaterialUniforms {
            base_color: self.base_color,
            // A cut-off of -1 keeps every pixel.
            params: [self.alpha_cutoff.unwrap_or(-1.0), 0.0, 0.0, 0.0],
            finish: self.finish,
            emissive: [self.emissive[0], self.emissive[1], self.emissive[2], 0.0],
            coat: self.coat,
            sheen: self.sheen,
        }
    }
}

/// `MaterialUniforms` in `shaders/material.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MaterialUniforms {
    base_color: [f32; 4],
    /// `[alpha_cutoff, 0, 0, 0]`.
    params: [f32; 4],
    finish: [f32; 4],
    emissive: [f32; 4],
    coat: [f32; 4],
    sheen: [f32; 4],
}

/// A [`Material`] uploaded for drawing: its bind group and whether it needs
/// the pipeline that draws both sides.
pub struct GpuMaterial {
    bind_group: wgpu::BindGroup,
    double_sided: bool,
}

impl GpuMaterial {
    pub(crate) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ic3d material layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        })
    }

    pub(crate) fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        material: &Material,
    ) -> Self {
        let white = MaterialTexture::new(vec![255; 4], 1, 1);
        let image = material.base_color_texture.as_ref().unwrap_or(&white);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ic3d base colour"),
            size: wgpu::Extent3d {
                width: image.width,
                height: image.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: image.level_count(),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let (mut w, mut h) = (image.width, image.height);
        for (level, pixels) in image.levels.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
        let address = |repeat: bool| {
            if repeat {
                wgpu::AddressMode::Repeat
            } else {
                wgpu::AddressMode::ClampToEdge
            }
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ic3d base colour sampler"),
            address_mode_u: address(image.repeat[0]),
            address_mode_v: address(image.repeat[1]),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ic3d material uniforms"),
            contents: bytemuck::bytes_of(&material.uniforms()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ic3d material"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Self {
            bind_group,
            double_sided: material.double_sided,
        }
    }

    pub(crate) fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Whether it draws both sides of each face.
    #[must_use]
    pub fn double_sided(&self) -> bool {
        self.double_sided
    }
}

#[cfg(test)]
#[path = "material_tests.rs"]
mod tests;
