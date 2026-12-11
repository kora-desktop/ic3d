//! Shadow map pass — depth-only render from the light's perspective.

use crate::pipeline::gpu_types::{InstanceData, Vertex};
use crate::pipeline::lod::{params_range, LodDraw};
use crate::pipeline::material::GpuMaterial;
use iced::wgpu;

/// Shadow map resolution and GPU resources.
pub struct ShadowPass {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    depth_view: wgpu::TextureView,
    /// The shadow map texture view, bindable as a texture in the main pass.
    pub shadow_texture_view: wgpu::TextureView,
    pub shadow_sampler: wgpu::Sampler,
    pub size: u32,
}

impl ShadowPass {
    /// Create the shadow pass with the given map resolution.
    ///
    /// `light_buffer` is the storage buffer containing `GpuLight` array —
    /// the shadow vertex shader reads `lights[0].shadow_projection`.
    pub fn new(device: &wgpu::Device, light_buffer: &wgpu::Buffer, size: u32) -> Self {
        // Shadow map depth texture
        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ic3d shadow map"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let shadow_texture_view =
            shadow_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Depth-only render target (same texture)
        let depth_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Comparison sampler for PCF
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ic3d shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Bind group: light storage buffer (vertex stage only)
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ic3d shadow bind group layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ic3d shadow bind group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: light_buffer.as_entire_binding(),
            }],
        });

        // Pipeline layout
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ic3d shadow pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        // Shader
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ic3d shadow shader"),
            source: wgpu::ShaderSource::Wgsl(crate::pipeline::shaders::SHADOW_WGSL.into()),
        });

        // Depth-only pipeline
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ic3d shadow pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Some(Vertex::layout()), Some(InstanceData::layout())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                // No culling — all faces write depth so thin geometry
                // (caps, planes) is always represented in the shadow map.
                // Self-shadow acne is handled by depth bias + normal offset.
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                // Hardware depth bias pushes stored depth slightly away from
                // the light, preventing self-shadow acne on front faces.
                // Slope bias adapts to grazing-angle surfaces automatically.
                bias: wgpu::DepthBiasState {
                    constant: 4,
                    slope_scale: 4.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None, // depth-only
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            bind_group,
            depth_view,
            shadow_texture_view,
            shadow_sampler,
            size,
        }
    }

    /// Record the shadow depth pass.
    pub fn render(&self, encoder: &mut wgpu::CommandEncoder, draws: &[DrawCall<'_>]) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ic3d shadow pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_viewport(0.0, 0.0, self.size as f32, self.size as f32, 0.0, 1.0);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);

        for draw in draws {
            draw.record_geometry(&mut pass);
        }
    }
}

/// A single instanced draw call.
pub struct DrawCall<'a> {
    pub vertex_buffer: &'a wgpu::Buffer,
    /// `u32` indices into `vertex_buffer`, for an indexed draw.
    pub index_buffer: Option<&'a wgpu::Buffer>,
    /// A colour per vertex (`Unorm8x4`, sRGB); white when `None`.
    pub color_buffer: Option<&'a wgpu::Buffer>,
    /// The surface material; the pipeline's white when `None`.
    pub material: Option<&'a GpuMaterial>,
    pub instance_buffer: &'a wgpu::Buffer,
    /// Vertices to draw, or indices when `index_buffer` is set.
    pub vertex_count: u32,
    /// The first index drawn when `index_buffer` is set.
    pub first_index: u32,
    /// The level of detail drawn and its morph toward the next coarser one;
    /// `None` for a mesh without levels.
    pub lod: Option<LodDraw<'a>>,
    pub instance_range: std::ops::Range<u32>,
}

impl<'a> DrawCall<'a> {
    /// The same draw with `material`.
    #[must_use]
    pub fn with_material(mut self, material: &'a GpuMaterial) -> Self {
        self.material = Some(material);
        self
    }

    /// Bind the colours (or `white`), the morph targets and the level from
    /// `lod_params`, the material's bind group at group 2 when given, and the
    /// geometry, and draw into `pass`.
    pub fn record(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        white: &wgpu::Buffer,
        lod_params: &wgpu::Buffer,
        material: Option<&GpuMaterial>,
    ) {
        pass.set_vertex_buffer(2, self.color_buffer.unwrap_or(white).slice(..));
        // Without levels no vertex morphs, so the vertices stand in for the
        // targets: they are larger than the targets would be.
        let targets = self.lod.as_ref().map_or(self.vertex_buffer, |l| l.targets);
        pass.set_vertex_buffer(3, targets.slice(..));
        let params = params_range(self.lod.as_ref().map(|l| (l.level, l.weight)));
        pass.set_vertex_buffer(4, lod_params.slice(params));
        if let Some(material) = material {
            pass.set_bind_group(2, material.bind_group(), &[]);
        }
        self.record_geometry(pass);
    }

    /// Bind the vertices, instances and indices and draw: what a depth-only
    /// pass needs.
    pub fn record_geometry(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        match self.index_buffer {
            Some(indices) => {
                pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                let first = self.first_index;
                pass.draw_indexed(
                    first..first + self.vertex_count,
                    0,
                    self.instance_range.clone(),
                );
            }
            None => pass.draw(0..self.vertex_count, self.instance_range.clone()),
        }
    }
}
