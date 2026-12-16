//! GPU integration tests for `RenderPipeline3D`.

#[path = "gpu_helper.rs"]
mod gpu_helper;

use ic3d::wgpu;
use ic3d::{
    compose_shader, CustomUniformBuffer, Mesh, OrthographicCamera, PipelineConfig,
    RenderPipeline3D, Scene, Transform, BLINN_PHONG_WGSL,
};

fn default_shader() -> String {
    compose_shader(BLINN_PHONG_WGSL)
}

fn output_format() -> wgpu::TextureFormat {
    wgpu::TextureFormat::Bgra8UnormSrgb
}

#[test]
fn creation_default_config() {
    let (device, _queue) = gpu_helper::gpu();
    let shader = default_shader();
    let _pipeline =
        RenderPipeline3D::new(&device, output_format(), &shader, PipelineConfig::default());
}

#[test]
fn creation_small_shadow_map() {
    let (device, _queue) = gpu_helper::gpu();
    let shader = default_shader();
    let config = PipelineConfig::default().shadow_map_size(1);
    let _pipeline = RenderPipeline3D::new(&device, output_format(), &shader, config);
}

#[test]
fn creation_no_msaa() {
    let (device, _queue) = gpu_helper::gpu();
    let shader = default_shader();
    let config = PipelineConfig::default().msaa_samples(1);
    let _pipeline = RenderPipeline3D::new(&device, output_format(), &shader, config);
}

#[test]
fn creation_with_custom_uniforms() {
    let (device, _queue) = gpu_helper::gpu();
    let custom = CustomUniformBuffer::new(&device, 16);
    let shader = default_shader();
    let config = PipelineConfig::default().custom_bind_group_layout(custom.layout());
    let _pipeline = RenderPipeline3D::new(&device, output_format(), &shader, config);
}

#[test]
fn set_clear_color() {
    let (device, _queue) = gpu_helper::gpu();
    let shader = default_shader();
    let mut pipeline =
        RenderPipeline3D::new(&device, output_format(), &shader, PipelineConfig::default());
    pipeline.set_clear_color(wgpu::Color::BLACK);
}

/// Use `msaa_samples(1)` in all tests that call `prepare_scene`, `render`, or
/// `warmup` because lavapipe (Mesa software Vulkan in CI) segfaults on 4× MSAA.
fn ci_config() -> PipelineConfig<'static> {
    PipelineConfig::default().msaa_samples(1)
}

#[test]
fn prepare_empty_scene() {
    let (device, queue) = gpu_helper::gpu();
    let shader = default_shader();
    let mut pipeline = RenderPipeline3D::new(&device, output_format(), &shader, ci_config());

    let scene = Scene::new(&OrthographicCamera::new()).build();
    pipeline.prepare_scene(&device, &queue, (64, 64), &scene, &[]);
}

#[test]
fn prepare_with_instances() {
    let (device, queue) = gpu_helper::gpu();
    let shader = default_shader();
    let mut pipeline = RenderPipeline3D::new(&device, output_format(), &shader, ci_config());

    let scene = Scene::new(&OrthographicCamera::new()).build();
    let instances: Vec<_> = (0..10)
        .map(|_| Transform::default().to_instance([1.0, 1.0, 1.0, 1.0]))
        .collect();
    pipeline.prepare_scene(&device, &queue, (128, 128), &scene, &instances);
}

#[test]
fn prepare_resize_triggers_msaa_rebuild() {
    let (device, queue) = gpu_helper::gpu();
    let shader = default_shader();
    let mut pipeline = RenderPipeline3D::new(&device, output_format(), &shader, ci_config());

    let scene = Scene::new(&OrthographicCamera::new()).build();
    pipeline.prepare_scene(&device, &queue, (64, 64), &scene, &[]);
    pipeline.prepare_scene(&device, &queue, (256, 256), &scene, &[]);
}

#[test]
fn draw_builds_draw_call() {
    let (device, _queue) = gpu_helper::gpu();
    let shader = default_shader();
    let pipeline =
        RenderPipeline3D::new(&device, output_format(), &shader, PipelineConfig::default());

    let cube = Mesh::cube(1.0).upload(&device);
    let call = pipeline.draw(&cube, 0..1);
    assert_eq!(call.vertex_count, 36);
}

#[test]
fn full_render_cycle() {
    let (device, queue) = gpu_helper::gpu();
    let shader = default_shader();
    let mut pipeline = RenderPipeline3D::new(&device, output_format(), &shader, ci_config());

    let scene = Scene::new(&OrthographicCamera::new()).build();
    let instance = Transform::default().to_instance([1.0, 0.5, 0.5, 1.0]);
    pipeline.prepare_scene(&device, &queue, (64, 64), &scene, &[instance]);

    let cube = Mesh::cube(1.0).upload(&device);

    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: output_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("test encoder"),
    });

    pipeline.render(
        &mut encoder,
        &target_view,
        (0, 0, 64, 64),
        &[pipeline.draw(&cube, 0..1)],
        None,
    );

    queue.submit(std::iter::once(encoder.finish()));
}

#[test]
fn warmup_completes() {
    let (device, queue) = gpu_helper::gpu();
    let shader = default_shader();
    let mut pipeline = RenderPipeline3D::new(&device, output_format(), &shader, ci_config());

    let cube = Mesh::cube(1.0).upload(&device);
    pipeline.warmup(&device, &queue, &[cube.buffer()], None);
}

#[test]
fn warmup_with_custom_uniforms() {
    let (device, queue) = gpu_helper::gpu();
    let custom = CustomUniformBuffer::new(&device, 16);
    let shader = default_shader();
    let config = ci_config().custom_bind_group_layout(custom.layout());
    let mut pipeline = RenderPipeline3D::new(&device, output_format(), &shader, config);

    custom.write(&queue, &[0u8; 16]);
    let cube = Mesh::cube(1.0).upload(&device);
    pipeline.warmup(&device, &queue, &[cube.buffer()], Some(custom.bind_group()));
}

/// An indexed strip of `triangles` triangles along x, sharing edges.
fn strip(triangles: u32) -> Mesh {
    let vertices = (0..triangles + 2)
        .map(|i| ic3d::Vertex {
            pos: [i as f32 * 0.001, (i % 2) as f32 * 0.001, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
        })
        .collect();
    let indices = (0..triangles).flat_map(|t| [t, t + 1, t + 2]).collect();
    Mesh::indexed(vertices, indices, "strip")
}

#[test]
fn large_mesh_uploads_in_chunks() {
    let (device, queue) = gpu_helper::gpu();
    let shader = default_shader();
    let mut pipeline = RenderPipeline3D::new(&device, output_format(), &shader, ci_config());
    let per_chunk = ic3d::MeshBuffer::CHUNK_TRIANGLES as u32;
    let mesh = strip(per_chunk + 10).upload(&device);
    assert_eq!(mesh.chunk_count(), 2);

    let draws = pipeline.draw_all(&mesh, 0..1);
    assert_eq!(draws.len(), 2);
    assert!(draws.iter().all(|d| d.index_buffer.is_some()));
    assert_eq!(draws[0].vertex_count, per_chunk * 3);
    assert_eq!(draws[1].vertex_count, 30);
    drop(draws);

    let scene = Scene::new(&OrthographicCamera::new()).build();
    let instance = Transform::default().to_instance([1.0, 0.5, 0.5, 1.0]);
    pipeline.prepare_scene(&device, &queue, (64, 64), &scene, &[instance]);
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: output_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("test encoder"),
    });
    let view_projection = ic3d::glam::Mat4::from_cols_array_2d(&scene.uniforms.view_projection);
    let casters = pipeline.draw_all(&mesh, 0..1);
    let visible =
        pipeline.draw_visible(&mesh, 0..1, view_projection, &[ic3d::glam::Mat4::IDENTITY]);
    pipeline.render_with_casters(
        &mut encoder,
        &target_view,
        (0, 0, 64, 64),
        &casters,
        &visible,
        None,
    );
    queue.submit(std::iter::once(encoder.finish()));
    assert!(pollster::block_on(scope.pop()).is_none());
}

#[test]
fn chunks_out_of_view_are_skipped() {
    let (device, _queue) = gpu_helper::gpu();
    let shader = default_shader();
    let pipeline = RenderPipeline3D::new(&device, output_format(), &shader, ci_config());
    let mesh = strip(ic3d::MeshBuffer::CHUNK_TRIANGLES as u32 + 10).upload(&device);
    let scene = Scene::new(&OrthographicCamera::new()).build();
    let view_projection = ic3d::glam::Mat4::from_cols_array_2d(&scene.uniforms.view_projection);
    let far_away = ic3d::glam::Mat4::from_translation(ic3d::glam::Vec3::new(1.0e6, 0.0, 0.0));
    assert!(pipeline
        .draw_visible(&mesh, 0..1, view_projection, &[far_away])
        .is_empty());
    // A mesh of one chunk is always drawn.
    let cube = Mesh::cube(1.0).upload(&device);
    assert_eq!(
        pipeline
            .draw_visible(&cube, 0..1, view_projection, &[far_away])
            .len(),
        1
    );
}

/// A 64 by 64 target filled with red, drawn over by a scene with a cube and
/// an overlay cube in `bounds`, as rows of RGBA.
fn over_red(bounds: (u32, u32, u32, u32)) -> Vec<[u8; 4]> {
    const SIZE: u32 = 64;
    let (device, queue) = gpu_helper::gpu();
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut pipeline = RenderPipeline3D::new(&device, format, &default_shader(), ci_config());
    pipeline.set_clear_color(wgpu::Color::BLUE);
    let instance = Transform::default().to_instance([0.0, 1.0, 0.0, 1.0]);
    let scene = Scene::new(&OrthographicCamera::new()).build();
    pipeline.prepare_scene(&device, &queue, (SIZE, SIZE), &scene, &[instance]);
    pipeline.prepare_overlay(&device, &queue, &[instance]);
    let cube = Mesh::cube(1.0).upload(&device);

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test window"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("the rest of the window"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::RED),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    }));
    pipeline.render(
        &mut encoder,
        &view,
        bounds,
        &[pipeline.draw(&cube, 0..1)],
        None,
    );
    pipeline.render_overlay(
        &mut encoder,
        &view,
        bounds,
        &[pipeline.draw_overlay(&cube, 0..1)],
        None,
    );

    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test readback"),
        size: u64::from(SIZE * SIZE * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 4),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = buffer.slice(..).get_mapped_range().unwrap().to_vec();
    bytes
        .chunks_exact(4)
        .map(|p| [p[0], p[1], p[2], p[3]])
        .collect()
}

#[test]
fn a_scene_in_part_of_a_window_leaves_the_rest() {
    const RED: [u8; 4] = [255, 0, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    let (x, y, w, h) = (16, 8, 32, 40);
    let pixels = over_red((x, y, w, h));
    for (i, &pixel) in pixels.iter().enumerate() {
        let (px, py) = (i as u32 % 64, i as u32 / 64);
        let inside = (x..x + w).contains(&px) && (y..y + h).contains(&py);
        assert_eq!(pixel != RED, inside, "{pixel:?} at {px}, {py}");
    }
    let at = |x: usize, y: usize| pixels[y * 64 + x];
    assert_eq!(at(16, 8), BLUE, "the clear color fills the bounds");
    assert_ne!(at(32, 28), BLUE, "the cube is in the middle of them");
}

#[test]
fn a_scene_over_a_whole_window_fills_it() {
    let pixels = over_red((0, 0, 64, 64));
    assert_eq!(pixels[0], [0, 0, 255, 255]);
    assert_ne!(pixels[32 * 64 + 32], [0, 0, 255, 255]);
}
