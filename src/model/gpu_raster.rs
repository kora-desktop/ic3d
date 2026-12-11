//! Stills of a model drawn on the GPU into an offscreen picture, lit and
//! framed as [`raster`](super::raster) draws them on the CPU, so the two can
//! be compared and a viewer's thumbnails can use whichever it has.

use super::raster::{RasterOptions, HEAD_LIGHT};
use super::{Mesh, Model};
use crate::camera::{Camera, OrbitCamera};
use crate::pipeline::gpu_types::{GpuLight, InstanceData, LIGHT_TYPE_DIRECTIONAL, MAX_LIGHTS};
use crate::pipeline::render_pipeline::{PipelineConfig, RenderPipeline3D};
use crate::pipeline::shaders::MATERIAL_PBR_WGSL;
use crate::scene::builder::Scene;
use glam::{Mat3, Mat4, Vec3};
use iced::wgpu;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Draws models offscreen on a GPU device, one still at a time.
pub struct GpuRaster {
    pipeline: RenderPipeline3D,
    options: RasterOptions,
    target: wgpu::Texture,
    readback: wgpu::Buffer,
    /// Bytes per readback row, padded as copies need.
    row: u32,
}

/// A camera given by its matrices.
struct Fixed {
    view: Mat4,
    projection: Mat4,
}

impl Camera for Fixed {
    fn view_matrix(&self) -> Mat4 {
        self.view
    }

    fn projection_matrix(&self) -> Mat4 {
        self.projection
    }
}

impl GpuRaster {
    /// A renderer of `options`' size, background and light on `device`,
    /// with `msaa` samples per pixel (1 or 4).
    #[must_use]
    pub fn new(device: &wgpu::Device, options: &RasterOptions, msaa: u32) -> Self {
        let (w, h) = (options.width.max(1), options.height.max(1));
        let shader = crate::compose_shader(MATERIAL_PBR_WGSL);
        let config = PipelineConfig::default().msaa_samples(msaa);
        let mut pipeline = RenderPipeline3D::new(device, FORMAT, &shader, config);
        let [r, g, b, a] = options.background.map(|c| f64::from(c) / 255.0);
        let linear = |c: f64| {
            if c <= 0.040_45 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        pipeline.set_clear_color(wgpu::Color {
            r: linear(r),
            g: linear(g),
            b: linear(b),
            a,
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ic3d still"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let row = (w * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ic3d still readback"),
            size: u64::from(row) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            options: RasterOptions {
                width: w,
                height: h,
                ..*options
            },
            target,
            readback,
            row,
        }
    }

    /// Draw `model` seen by `camera`, at rest or `pose` seconds into an
    /// animation, as straight sRGB RGBA rows.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &Model,
        camera: &OrbitCamera,
        pose: Option<(usize, f32)>,
    ) -> Vec<u8> {
        let aspect = self.aspect();
        let perspective = camera.camera(aspect);
        let view = Fixed {
            view: perspective.view_matrix(),
            projection: perspective.projection_matrix(),
        };
        self.draw(device, queue, model, &view, pose)
    }

    /// Draw `model` framed from the usual three-quarter angle.
    pub fn thumbnail(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &Model,
    ) -> Vec<u8> {
        let bounds = model.bounds();
        let camera = OrbitCamera::new().framing(bounds.center(), bounds.radius());
        self.render(device, queue, model, &camera, None)
    }

    /// Draw `model` through camera `index` of [`Model::cameras`]; `None`
    /// when there is no such camera.
    pub fn render_camera(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &Model,
        index: usize,
        pose: Option<(usize, f32)>,
    ) -> Option<Vec<u8>> {
        let camera = model.cameras().get(index)?;
        let view = Fixed {
            view: model.camera_view(index, pose)?,
            projection: camera.projection_matrix(self.aspect()),
        };
        Some(self.draw(device, queue, model, &view, pose))
    }

    #[allow(clippy::cast_precision_loss)]
    fn aspect(&self) -> f32 {
        self.options.width as f32 / self.options.height as f32
    }

    #[allow(clippy::too_many_lines)]
    fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &Model,
        camera: &Fixed,
        pose: Option<(usize, f32)>,
    ) -> Vec<u8> {
        let (w, h) = (self.options.width, self.options.height);
        let world = camera.view.inverse();
        let (right, up, forward) = (
            world.x_axis.truncate(),
            world.y_axis.truncate(),
            -world.z_axis.truncate(),
        );
        let l = self.options.light.normalize_or_zero();
        let towards = (right * l.x + up * l.y - forward * l.z).normalize_or_zero();
        let head = GpuLight {
            shadow_projection: [[0.0; 4]; 4],
            direction: (-towards).to_array(),
            light_type: LIGHT_TYPE_DIRECTIONAL,
            color: [1.0; 3],
            intensity: HEAD_LIGHT,
            position: [0.0; 3],
            range: 0.0,
            inner_cone_cos: 1.0,
            outer_cone_cos: 1.0,
            _pad: [0.0; 2],
        };
        #[allow(clippy::cast_precision_loss)]
        let mut scene = Scene::new(camera)
            .ambient(self.options.ambient * 4.0)
            .screen_size(w as f32, h as f32)
            .gpu_light(head);
        for light in model.placed_lights(pose).iter().take(MAX_LIGHTS - 1) {
            scene = scene.gpu_light(light.to_gpu_light());
        }
        let scene = scene.build();

        let materials = model.materials_at(pose);
        let gpu_materials: Vec<_> = model
            .gpu_materials(pose)
            .iter()
            .map(|m| self.pipeline.upload_material(device, queue, m))
            .collect();
        let fallback = self.pipeline.upload_material(
            device,
            queue,
            &crate::Material::default().with_double_sided(true),
        );
        let visible = model.part_visibility(pose);
        let transforms = model.part_transforms(pose);
        let mut instances = Vec::new();
        // (material index, mesh, blended depth)
        let mut parts = Vec::new();
        for (index, (part, matrix)) in model.parts().iter().zip(transforms).enumerate() {
            if !visible[index] {
                continue;
            }
            let material = part.material().and_then(|i| materials.get(i));
            let set = material.map_or(0, Model::gpu_uv_set);
            let posed = model.posed_mesh(index, pose);
            let (mesh, matrix) = match &posed {
                Some(mesh) => (mesh, Mat4::IDENTITY),
                None => (part.mesh(), matrix),
            };
            let mesh = gpu_mesh(mesh, part.colors(), part.texcoords(set).filter(|_| set > 0));
            let blended = part
                .material()
                .and_then(|i| gpu_materials.get(i))
                .is_some_and(crate::GpuMaterial::blend);
            let depth = blended.then(|| {
                let n = mesh.vertices().len().max(1);
                #[allow(clippy::cast_precision_loss)]
                let centre = mesh
                    .vertices()
                    .iter()
                    .fold(Vec3::ZERO, |sum, v| sum + Vec3::from(v.pos))
                    / n as f32;
                (matrix.transform_point3(centre) - world.w_axis.truncate()).dot(forward)
            });
            let normal = Mat3::from_mat4(matrix).inverse().transpose();
            instances.push(InstanceData {
                model: matrix.to_cols_array_2d(),
                normal_mat: normal.to_cols_array_2d(),
                _pad: [0.0; 3],
                material: [1.0; 4],
            });
            parts.push((part.material(), mesh.upload(device), depth));
        }
        self.pipeline
            .prepare_scene(device, queue, (w, h), &scene, &instances);

        // Opaque parts first, then blended ones from the farthest.
        let mut order: Vec<usize> = (0..parts.len()).collect();
        order.sort_by(|&a, &b| match (parts[a].2, parts[b].2) {
            (None, None) => a.cmp(&b),
            (None, Some(_)) => std::cmp::Ordering::Less,
            (Some(_), None) => std::cmp::Ordering::Greater,
            (Some(x), Some(y)) => y.total_cmp(&x),
        });
        let mut draws = Vec::new();
        for i in order {
            let (material, buffer, _) = &parts[i];
            let material = material
                .and_then(|m| gpu_materials.get(m))
                .unwrap_or(&fallback);
            #[allow(clippy::cast_possible_truncation)]
            let instance = i as u32;
            draws.extend(
                self.pipeline
                    .draw_all(buffer, instance..instance + 1)
                    .into_iter()
                    .map(|d| d.with_material(material)),
            );
        }

        let view = self
            .target
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ic3d still"),
        });
        self.pipeline
            .render_with_casters(&mut encoder, &view, (0, 0, w, h), &[], &draws, None);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        drop(draws);
        queue.submit(std::iter::once(encoder.finish()));
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        {
            let data = slice.get_mapped_range().expect("the readback is mapped");
            for y in 0..h {
                let start = (y * self.row) as usize;
                out.extend_from_slice(&data[start..start + (w * 4) as usize]);
            }
        }
        self.readback.unmap();
        out
    }
}

/// The mesh the GPU draws for a part: its colours, and UV set `uv` in place
/// of the first when the part's textures read another.
fn gpu_mesh(mesh: &Mesh, colors: Option<&[[f32; 4]]>, uv: Option<&[[f32; 2]]>) -> Mesh {
    let mut out = match uv {
        Some(uv) if uv.len() == mesh.vertices().len() => {
            let vertices = mesh
                .vertices()
                .iter()
                .zip(uv)
                .map(|(v, uv)| crate::Vertex { uv: *uv, ..*v })
                .collect();
            Mesh::custom(vertices, "model part")
        }
        _ => mesh.clone(),
    };
    if let Some(colors) = colors {
        out = out.with_colors(colors);
    }
    out
}
