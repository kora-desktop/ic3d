//! GPU integration tests for meshes with levels of detail.
#![cfg(feature = "lod")]

#[path = "gpu_helper.rs"]
mod gpu_helper;

use ic3d::glam::{Mat4, Vec3};
use ic3d::wgpu;
use ic3d::{
    compose_shader, LodView, Mesh, PerspectiveCamera, PipelineConfig, RenderPipeline3D, Scene,
    Transform, BLINN_PHONG_WGSL,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

fn pipeline(device: &wgpu::Device) -> RenderPipeline3D {
    let config = PipelineConfig::default().shadow_map_size(256);
    RenderPipeline3D::new(device, FORMAT, &compose_shader(BLINN_PHONG_WGSL), config)
}

fn view_from(distance: f32) -> LodView {
    let eye = Vec3::new(0.0, 0.0, distance);
    let projection = Mat4::perspective_rh(1.0, 1.0, 0.01, 10_000.0);
    let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
    LodView::new(projection * view, eye, 512.0)
}

#[test]
fn far_meshes_draw_fewer_triangles() {
    let (device, _queue) = gpu_helper::gpu();
    let pipeline = pipeline(&device);
    let sphere = Mesh::sphere(1.0, 120, 120);
    let mesh = sphere.lod().upload(&device);
    let count = |distance: f32| -> u32 {
        pipeline
            .draw_lod(&mesh, 0..1, &view_from(distance), &[Mat4::IDENTITY])
            .iter()
            .map(|d| d.vertex_count)
            .sum()
    };
    let near = count(1.5);
    let far = count(500.0);
    assert_eq!(near as usize, sphere.triangle_count() * 3);
    assert!(far * 8 < near, "far {far}, near {near}");
}

#[test]
fn draws_carry_their_level_and_weight() {
    let (device, _queue) = gpu_helper::gpu();
    let pipeline = pipeline(&device);
    let mesh = Mesh::sphere(1.0, 120, 120).lod().upload(&device);
    let draws = pipeline.draw_lod(&mesh, 0..1, &view_from(100.0), &[Mat4::IDENTITY]);
    let lod = draws[0].lod.expect("a mesh with levels");
    assert!(lod.level > 0);
    assert!((0.0..=1.0).contains(&lod.weight));
    // A plain mesh has no levels.
    let cube = Mesh::cube(1.0).upload(&device);
    let draws = pipeline.draw_lod(&cube, 0..1, &view_from(100.0), &[Mat4::IDENTITY]);
    assert!(draws[0].lod.is_none());
}

#[test]
fn chunks_out_of_view_are_skipped_unless_casting_shadows() {
    let (device, _queue) = gpu_helper::gpu();
    let pipeline = pipeline(&device);
    let mesh = Mesh::sphere(1.0, 400, 200).lod().upload(&device);
    assert!(mesh.chunk_count() > 1);
    let behind = Mat4::from_translation(Vec3::new(0.0, 0.0, 50.0));
    let view = view_from(10.0);
    assert!(pipeline.draw_lod(&mesh, 0..1, &view, &[behind]).is_empty());
    let casters = pipeline.draw_lod(&mesh, 0..1, &view.cull(false), &[behind]);
    assert_eq!(casters.len(), mesh.chunk_count());
}

#[test]
fn morphing_levels_render_without_errors() {
    let (device, queue) = gpu_helper::gpu();
    let mut pipeline = pipeline(&device);
    let mesh = Mesh::sphere(1.0, 120, 120).lod().upload(&device);
    let camera = PerspectiveCamera::new().position(Vec3::new(0.0, 0.0, 30.0));
    let scene = Scene::new(&camera).build();
    let instance = Transform::default().to_instance([1.0, 0.5, 0.5, 1.0]);
    pipeline.prepare_scene(&device, &queue, (64, 64), &scene, &[instance]);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("lod target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target = target.create_view(&wgpu::TextureViewDescriptor::default());
    let view_projection = Mat4::from_cols_array_2d(&scene.uniforms.view_projection);
    let eye = Vec3::from(scene.uniforms.camera_position);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    for distance in [1.0, 4.0, 16.0] {
        let view = LodView::new(view_projection, eye * distance, 64.0);
        let casters = pipeline.draw_lod(&mesh, 0..1, &view.cull(false), &[Mat4::IDENTITY]);
        let draws = pipeline.draw_lod(&mesh, 0..1, &view, &[Mat4::IDENTITY]);
        pipeline.render_with_casters(
            &mut encoder,
            &target,
            (0, 0, 64, 64),
            &casters,
            &draws,
            None,
        );
    }
    queue.submit([encoder.finish()]);
    assert!(pollster::block_on(scope.pop()).is_none());
}
