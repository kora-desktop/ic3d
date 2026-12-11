//! GPU integration tests for streaming levels of detail under a budget.
#![cfg(feature = "lod")]

#[path = "gpu_helper.rs"]
mod gpu_helper;

use ic3d::glam::{Mat4, Vec3};
use ic3d::wgpu;
use ic3d::{
    compose_shader, stream, LodView, Mesh, PipelineConfig, RenderPipeline3D, StreamBudget,
    BLINN_PHONG_WGSL,
};

fn view_from(distance: f32) -> LodView {
    let eye = Vec3::new(0.0, 0.0, distance);
    let projection = Mat4::perspective_rh(1.0, 1.0, 0.01, 10_000.0);
    let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
    LodView::new(projection * view, eye, 1024.0)
}

fn triangles(pipeline: &RenderPipeline3D, mesh: &ic3d::MeshBuffer, view: &LodView) -> u32 {
    pipeline
        .draw_lod(mesh, 0..1, view, &[Mat4::IDENTITY])
        .iter()
        .map(|d| d.vertex_count / 3)
        .sum()
}

fn pipeline(device: &wgpu::Device) -> RenderPipeline3D {
    let config = PipelineConfig::default().shadow_map_size(256);
    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    RenderPipeline3D::new(device, format, &compose_shader(BLINN_PHONG_WGSL), config)
}

#[test]
fn coarse_levels_draw_first_and_refine_when_close() {
    let (device, _queue) = gpu_helper::gpu();
    let pipeline = pipeline(&device);
    let sphere = Mesh::sphere(1.0, 400, 200);
    let lod = sphere.lod();
    let mut meshes = vec![lod.upload_streaming(&device)];
    let models = vec![vec![Mat4::IDENTITY]];
    let close = view_from(1.2);
    let first = triangles(&pipeline, &meshes[0], &close);
    assert_eq!(first as usize, lod.coarsest_triangle_count());

    let budget = StreamBudget::new(1 << 30, 1 << 30);
    let stats = stream(&device, &mut meshes, &models, &close, &budget);
    assert!(stats.uploaded_bytes > 0);
    assert!(triangles(&pipeline, &meshes[0], &close) > first * 4);
}

#[test]
fn uploads_stop_at_the_per_frame_limit() {
    let (device, _queue) = gpu_helper::gpu();
    let lod = Mesh::sphere(1.0, 400, 200).lod();
    assert!(lod.chunk_count() > 1);
    let mut meshes = vec![lod.upload_streaming(&device)];
    let models = vec![vec![Mat4::IDENTITY]];
    // One byte a frame still moves one chunk forward.
    let budget = StreamBudget::new(1 << 30, 1);
    let stats = stream(&device, &mut meshes, &models, &view_from(1.2), &budget);
    assert!(stats.pending > 0);
    let next = stream(&device, &mut meshes, &models, &view_from(1.2), &budget);
    assert!(next.pending < stats.pending);
}

#[test]
fn residency_stays_under_the_budget() {
    let (device, _queue) = gpu_helper::gpu();
    let lod = Mesh::sphere(1.0, 400, 200).lod();
    let mut meshes = vec![lod.upload_streaming(&device)];
    let models = vec![vec![Mat4::IDENTITY]];
    let coarse = stream(
        &device,
        &mut meshes,
        &models,
        &view_from(1e5),
        &StreamBudget::default(),
    );
    let budget = StreamBudget::new(coarse.resident_bytes + (256 << 10), 1 << 30);
    for _ in 0..4 {
        let stats = stream(&device, &mut meshes, &models, &view_from(1.2), &budget);
        assert!(stats.resident_bytes <= budget.resident_bytes());
    }
}

/// A view from 1.2 units in front of a unit sphere at `center`.
fn view_of(center: Vec3) -> LodView {
    let eye = center + Vec3::Z * 1.2;
    let projection = Mat4::perspective_rh(1.0, 1.0, 0.01, 10_000.0);
    LodView::new(
        projection * Mat4::look_at_rh(eye, center, Vec3::Y),
        eye,
        1024.0,
    )
}

#[test]
fn spare_detail_goes_when_another_mesh_needs_room() {
    let (device, _queue) = gpu_helper::gpu();
    let pipeline = pipeline(&device);
    let lod = Mesh::sphere(1.0, 400, 200).lod();
    let mut meshes = vec![lod.upload_streaming(&device), lod.upload_streaming(&device)];
    let (left, right) = (Vec3::X * -10.0, Vec3::X * 10.0);
    let models = vec![
        vec![Mat4::from_translation(left)],
        vec![Mat4::from_translation(right)],
    ];
    let all = StreamBudget::new(1 << 30, 1 << 30);
    // Close to one sphere, then the other, out of view of the first: with
    // room for about one sphere's detail, the first's detail makes way.
    let full = stream(&device, &mut meshes, &models, &view_of(left), &all).resident_bytes;
    let tight = StreamBudget::new(full, 1 << 30);
    let drawn = |meshes: &[ic3d::MeshBuffer]| {
        pipeline
            .draw_lod(&meshes[1], 0..1, &view_of(right), &models[1])
            .iter()
            .map(|d| d.vertex_count / 3)
            .sum::<u32>()
    };
    let before = drawn(&meshes);
    let stats = stream(&device, &mut meshes, &models, &view_of(right), &tight);
    assert!(stats.resident_bytes <= full);
    assert!(drawn(&meshes) > before);
}
