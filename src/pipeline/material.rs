//! Surface materials drawn on the GPU: the glTF metal-rough model with its
//! textures and extension layers, alpha cut-out and blending, and
//! double-sided faces. Bound at `@group(2)`; `shaders/material.wgsl` shades it.

use iced::wgpu;
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// A material's textures, in the order `shaders/material.wgsl` binds them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialSlot {
    /// Base colour (sRGB), times the base colour factor.
    BaseColor,
    /// Roughness in green and metallic in blue (linear).
    MetallicRoughness,
    /// A tangent-space normal map (linear).
    Normal,
    /// Ambient occlusion in red (linear).
    Occlusion,
    /// Emitted light (sRGB), times the emissive factor.
    Emissive,
    /// Transmission strength in red (linear).
    Transmission,
    /// Clearcoat strength in red (linear).
    Clearcoat,
    /// Sheen colour (sRGB).
    Sheen,
}

impl MaterialSlot {
    /// Every slot, in binding order.
    pub const ALL: [Self; 8] = [
        Self::BaseColor,
        Self::MetallicRoughness,
        Self::Normal,
        Self::Occlusion,
        Self::Emissive,
        Self::Transmission,
        Self::Clearcoat,
        Self::Sheen,
    ];

    /// Whether its texels are colours stored as sRGB.
    #[must_use]
    pub fn is_color(self) -> bool {
        matches!(self, Self::BaseColor | Self::Emissive | Self::Sheen)
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// An RGBA8 image with its mip chain, built when it is made (off the render
/// thread, where a viewer reads its model), how it repeats, and the
/// transform applied to the UVs it is read at.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialTexture {
    /// Mip levels, full size first, each tightly packed RGBA rows.
    levels: Arc<[Vec<u8>]>,
    width: u32,
    height: u32,
    address: [wgpu::AddressMode; 2],
    /// Rows of the 2×3 UV transform: `u' = a·(u, v, 1)`, `v' = b·(u, v, 1)`.
    transform: [[f32; 3]; 2],
}

impl MaterialTexture {
    /// An image of `width` × `height` straight RGBA pixels. A buffer of the
    /// wrong size gives a 1 × 1 white image. Whether the texels are sRGB
    /// colours or linear data follows the [`MaterialSlot`] it fills.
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
            address: [wgpu::AddressMode::Repeat; 2],
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        }
    }

    /// Whether it repeats across U and V (true) or stops at its edge.
    #[must_use]
    pub fn with_repeat(self, u: bool, v: bool) -> Self {
        let mode = |repeat| {
            if repeat {
                wgpu::AddressMode::Repeat
            } else {
                wgpu::AddressMode::ClampToEdge
            }
        };
        self.with_address(mode(u), mode(v))
    }

    /// How it continues past its edges across U and V.
    #[must_use]
    pub fn with_address(mut self, u: wgpu::AddressMode, v: wgpu::AddressMode) -> Self {
        self.address = [u, v];
        self
    }

    /// Scale the UVs, rotate them by `rotation` radians, then move them by
    /// `offset`, as `KHR_texture_transform` does.
    #[must_use]
    pub fn with_transform(mut self, offset: [f32; 2], rotation: f32, scale: [f32; 2]) -> Self {
        let (s, c) = rotation.sin_cos();
        self.transform = [
            [c * scale[0], s * scale[1], offset[0]],
            [-s * scale[0], c * scale[1], offset[1]],
        ];
        self
    }

    /// The UV a vertex's `uv` reads this texture at.
    #[must_use]
    pub fn map(&self, uv: [f32; 2]) -> [f32; 2] {
        let [a, b] = self.transform;
        [
            a[0] * uv[0] + a[1] * uv[1] + a[2],
            b[0] * uv[0] + b[1] * uv[1] + b[2],
        ]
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
    textures: [Option<MaterialTexture>; 8],
    alpha_cutoff: Option<f32>,
    double_sided: bool,
    blend: bool,
    unlit: bool,
    normal_scale: f32,
    occlusion_strength: f32,
    /// `[metallic, roughness, transmission, ior]`.
    finish: [f32; 4],
    emissive: [f32; 3],
    /// `[clearcoat, clearcoat roughness, sheen roughness, specular]`.
    coat: [f32; 4],
    /// Sheen colour and iridescence.
    sheen: [f32; 4],
    /// Specular colour and volume thickness.
    specular_color: [f32; 4],
    /// Attenuation colour and distance (0: none).
    attenuation: [f32; 4],
    /// `[film ior, film thickness (nm), anisotropy, anisotropy rotation]`.
    film: [f32; 4],
    /// Scatter colour and the share of light scattered.
    scatter: [f32; 4],
}

impl Default for Material {
    fn default() -> Self {
        Self {
            base_color: [1.0; 4],
            textures: Default::default(),
            alpha_cutoff: None,
            double_sided: false,
            blend: false,
            unlit: false,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            finish: [0.0, 1.0, 0.0, 1.5],
            emissive: [0.0; 3],
            coat: [0.0, 0.0, 0.0, 1.0],
            sheen: [0.0; 4],
            specular_color: [1.0, 1.0, 1.0, 0.0],
            attenuation: [1.0, 1.0, 1.0, 0.0],
            film: [1.3, 400.0, 0.0, 0.0],
            scatter: [1.0, 1.0, 1.0, 0.0],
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
    pub fn with_base_color_texture(self, texture: MaterialTexture) -> Self {
        self.with_texture(MaterialSlot::BaseColor, texture)
    }

    /// Fill `slot` with `texture`.
    #[must_use]
    pub fn with_texture(mut self, slot: MaterialSlot, texture: MaterialTexture) -> Self {
        self.textures[slot.index()] = Some(texture);
        self
    }

    /// Drop the pixels whose alpha is under `cutoff`, as leaves and fences do.
    #[must_use]
    pub fn with_alpha_cutoff(mut self, cutoff: f32) -> Self {
        self.alpha_cutoff = Some(cutoff);
        self
    }

    /// Blend it over what is behind by its alpha, drawn after the opaque
    /// surfaces without writing depth.
    #[must_use]
    pub fn with_blend(mut self, blend: bool) -> Self {
        self.blend = blend;
        self
    }

    /// Show the base colour as it is, without lighting.
    #[must_use]
    pub fn with_unlit(mut self, unlit: bool) -> Self {
        self.unlit = unlit;
        self
    }

    /// How strongly the normal map bends the surface (1 as drawn).
    #[must_use]
    pub fn with_normal_scale(mut self, scale: f32) -> Self {
        self.normal_scale = scale;
        self
    }

    /// How strongly the occlusion map darkens ambient light (0 to 1).
    #[must_use]
    pub fn with_occlusion_strength(mut self, strength: f32) -> Self {
        self.occlusion_strength = strength.clamp(0.0, 1.0);
        self
    }

    /// How metallic (0 to 1) and how rough (0 mirror to 1 matte) it is.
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

    /// Tint the dielectric reflection by linear RGB `color`.
    #[must_use]
    pub fn with_specular_color(mut self, color: [f32; 3]) -> Self {
        self.specular_color = [color[0], color[1], color[2], self.specular_color[3]];
        self
    }

    /// A volume `thickness` deep behind the surface, turning white light
    /// `color` after `distance` (`f32::INFINITY` for clear).
    #[must_use]
    pub fn with_volume(mut self, thickness: f32, color: [f32; 3], distance: f32) -> Self {
        self.specular_color[3] = thickness.max(0.0);
        let distance = if distance.is_finite() {
            distance.max(1e-6)
        } else {
            0.0
        };
        self.attenuation = [color[0], color[1], color[2], distance];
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

    /// The iridescent film's index of refraction and thickness in nanometres.
    #[must_use]
    pub fn with_film(mut self, ior: f32, thickness: f32) -> Self {
        self.film[0] = ior;
        self.film[1] = thickness;
        self
    }

    /// Stretch highlights by `strength` (-1 to 1) along the direction
    /// `rotation` radians from the texture's U.
    #[must_use]
    pub fn with_anisotropy(mut self, strength: f32, rotation: f32) -> Self {
        self.film[2] = strength.clamp(-1.0, 1.0);
        self.film[3] = rotation;
        self
    }

    /// Send `share` (0 to 1) of the light that would reach the diffuse
    /// surface under it and back out in `color` (linear RGB), reaching past
    /// the side the light falls on and glowing where light is behind.
    #[must_use]
    pub fn with_scatter(mut self, share: f32, color: [f32; 3]) -> Self {
        self.scatter = [color[0], color[1], color[2], share.clamp(0.0, 1.0)];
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
        self.texture(MaterialSlot::BaseColor)
    }

    /// The texture in `slot`, if any.
    #[must_use]
    pub fn texture(&self, slot: MaterialSlot) -> Option<&MaterialTexture> {
        self.textures[slot.index()].as_ref()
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

    /// Whether it blends over what is behind it.
    #[must_use]
    pub fn blend(&self) -> bool {
        self.blend
    }

    fn uniforms(&self) -> MaterialUniforms {
        let mut uv = [[0.0; 4]; 16];
        for slot in MaterialSlot::ALL {
            let Some(t) = self.texture(slot) else {
                uv[slot.index() * 2] = [1.0, 0.0, 0.0, 0.0];
                uv[slot.index() * 2 + 1] = [0.0, 1.0, 0.0, 0.0];
                continue;
            };
            let [a, b] = t.transform;
            // w of the first row marks a texture as present.
            uv[slot.index() * 2] = [a[0], a[1], a[2], 1.0];
            uv[slot.index() * 2 + 1] = [b[0], b[1], b[2], 0.0];
        }
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        MaterialUniforms {
            base_color: self.base_color,
            // A cut-off of -1 keeps every pixel.
            params: [
                self.alpha_cutoff.unwrap_or(-1.0),
                self.normal_scale,
                self.occlusion_strength,
                flag(self.unlit),
            ],
            finish: self.finish,
            emissive: [
                self.emissive[0],
                self.emissive[1],
                self.emissive[2],
                flag(self.blend),
            ],
            coat: self.coat,
            sheen: self.sheen,
            specular_color: self.specular_color,
            attenuation: self.attenuation,
            film: self.film,
            scatter: self.scatter,
            uv,
        }
    }
}

/// `MaterialUniforms` in `shaders/material.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MaterialUniforms {
    base_color: [f32; 4],
    /// `[alpha_cutoff, normal scale, occlusion strength, unlit]`.
    params: [f32; 4],
    finish: [f32; 4],
    /// Emitted light and whether it blends.
    emissive: [f32; 4],
    coat: [f32; 4],
    sheen: [f32; 4],
    specular_color: [f32; 4],
    attenuation: [f32; 4],
    film: [f32; 4],
    scatter: [f32; 4],
    /// Two rows of each slot's UV transform.
    uv: [[f32; 4]; 16],
}

/// A [`Material`] uploaded for drawing: its bind group, whether it needs
/// the pipeline that draws both sides, and whether it blends.
pub struct GpuMaterial {
    bind_group: wgpu::BindGroup,
    double_sided: bool,
    blend: bool,
}

impl GpuMaterial {
    pub(crate) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        for slot in MaterialSlot::ALL {
            let (texture, sampler) = bindings(slot);
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: texture,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: sampler,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ic3d material layout"),
            entries: &entries,
        })
    }

    pub(crate) fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        material: &Material,
    ) -> Self {
        let white = MaterialTexture::new(vec![255; 4], 1, 1);
        let images: Vec<(wgpu::TextureView, wgpu::Sampler)> = MaterialSlot::ALL
            .iter()
            .map(|&slot| {
                let image = material.texture(slot).unwrap_or(&white);
                upload_texture(device, queue, image, slot.is_color())
            })
            .collect();
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ic3d material uniforms"),
            contents: bytemuck::bytes_of(&material.uniforms()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniforms.as_entire_binding(),
        }];
        for (slot, (view, sampler)) in MaterialSlot::ALL.iter().zip(&images) {
            let (texture, sampler_binding) = bindings(*slot);
            entries.push(wgpu::BindGroupEntry {
                binding: texture,
                resource: wgpu::BindingResource::TextureView(view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: sampler_binding,
                resource: wgpu::BindingResource::Sampler(sampler),
            });
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ic3d material"),
            layout,
            entries: &entries,
        });
        Self {
            bind_group,
            double_sided: material.double_sided,
            blend: material.blend,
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

    /// Whether it blends over what is behind it.
    #[must_use]
    pub fn blend(&self) -> bool {
        self.blend
    }
}

/// The texture and sampler bindings of `slot`: base colour keeps 1 and 2,
/// the others follow in pairs.
fn bindings(slot: MaterialSlot) -> (u32, u32) {
    let i = slot.index() as u32;
    if i == 0 {
        (1, 2)
    } else {
        (1 + 2 * i, 2 + 2 * i)
    }
}

fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: &MaterialTexture,
    srgb: bool,
) -> (wgpu::TextureView, wgpu::Sampler) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ic3d material texture"),
        size: wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: image.level_count(),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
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
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("ic3d material sampler"),
        address_mode_u: image.address[0],
        address_mode_v: image.address[1],
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (view, sampler)
}

#[cfg(test)]
#[path = "material_tests.rs"]
mod tests;
