//! GPU tests for vertex colours and materials: render one frame and read
//! back the centre pixel.

#[path = "gpu_helper.rs"]
mod gpu_helper;

use ic3d::glam::Quat;
use ic3d::wgpu;
use ic3d::{
    compose_shader, Material, MaterialTexture, Mesh, OrthographicCamera, PipelineConfig,
    RenderPipeline3D, Scene, Transform, BLINN_PHONG_WGSL,
};

const SIZE: u32 = 64;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// The centre pixel after drawing `mesh` with `material` and `rotation`.
fn centre_pixel(mesh: &Mesh, material: Option<&Material>, rotation: Quat) -> [u8; 4] {
    let (device, queue) = gpu_helper::gpu();
    let shader = compose_shader(BLINN_PHONG_WGSL);
    // msaa 1: lavapipe in CI crashes on 4x.
    let config = PipelineConfig::default().msaa_samples(1);
    let mut pipeline = RenderPipeline3D::new(&device, FORMAT, &shader, config);
    pipeline.set_clear_color(wgpu::Color::BLACK);
    let scene = Scene::new(&OrthographicCamera::new()).build();
    let instance = Transform::default()
        .rotation(rotation)
        .to_instance([1.0, 1.0, 1.0, 1.0]);
    pipeline.prepare_scene(&device, &queue, (SIZE, SIZE), &scene, &[instance]);
    let mesh = mesh.upload(&device);
    let gpu_material = material.map(|m| pipeline.upload_material(&device, &queue, m));

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("material test target"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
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
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("material test readback"),
        size: u64::from(256 * SIZE),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("material test encoder"),
    });
    let casters = pipeline.draw_all(&mesh, 0..1);
    let draws: Vec<_> = pipeline
        .draw_all(&mesh, 0..1)
        .into_iter()
        .map(|d| match &gpu_material {
            Some(m) => d.with_material(m),
            None => d,
        })
        .collect();
    pipeline.render_with_casters(
        &mut encoder,
        &view,
        (0, 0, SIZE, SIZE),
        &casters,
        &draws,
        None,
    );
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(SIZE),
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));
    assert!(pollster::block_on(scope.pop()).is_none());

    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let bytes = readback.slice(..).get_mapped_range().expect("mapped");
    let at = (SIZE / 2 * 256 + SIZE / 2 * 4) as usize;
    [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
}

fn cube() -> Mesh {
    Mesh::cube(4.0)
}

#[test]
fn vertex_colours_tint_the_surface() {
    let white = centre_pixel(&cube(), None, Quat::IDENTITY);
    let red = vec![[1.0, 0.0, 0.0, 1.0]; cube().vertices().len()];
    let tinted = centre_pixel(&cube().with_colors(&red), None, Quat::IDENTITY);
    assert!(white[1] > 20, "lit white cube: {white:?}");
    assert!(tinted[0] > tinted[1] * 3, "red cube: {tinted:?}");
    assert!(tinted[1] < white[1] / 2, "white {white:?}, red {tinted:?}");
}

#[test]
fn base_colour_texture_and_factor_tint_the_surface() {
    let blue = MaterialTexture::new([0, 0, 255, 255].repeat(4 * 4), 4, 4);
    let material = Material::new([1.0, 1.0, 1.0, 1.0]).with_base_color_texture(blue);
    let textured = centre_pixel(&cube(), Some(&material), Quat::IDENTITY);
    assert!(textured[2] > textured[0] * 3, "blue texture: {textured:?}");

    let green = Material::new([0.0, 1.0, 0.0, 1.0]);
    let factored = centre_pixel(&cube(), Some(&green), Quat::IDENTITY);
    assert!(factored[1] > factored[0] * 3, "green factor: {factored:?}");
}

#[test]
fn alpha_cutoff_drops_transparent_texels() {
    let clear = MaterialTexture::new(vec![255, 255, 255, 0], 1, 1);
    let material = Material::default()
        .with_base_color_texture(clear)
        .with_alpha_cutoff(0.5);
    let cut = centre_pixel(&cube(), Some(&material), Quat::IDENTITY);
    assert_eq!(&cut[..3], &[0, 0, 0], "cut-out cube: {cut:?}");
}

#[test]
fn double_sided_draws_back_faces() {
    // A plane turned to face the camera, then turned away from it.
    let plane = Mesh::plane(4.0, 4.0);
    let toward = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let away = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    let drawn = |p: [u8; 4]| p[..3] != [0, 0, 0];

    let one_sided = [toward, away].map(|r| drawn(centre_pixel(&plane, None, r)));
    assert_eq!(one_sided.iter().filter(|d| **d).count(), 1, "{one_sided:?}");

    let both = Material::default().with_double_sided(true);
    let two_sided = [toward, away].map(|r| drawn(centre_pixel(&plane, Some(&both), r)));
    assert_eq!(two_sided, [true, true]);
}

/// Compile `fragment` with the engine preludes on the device, failing on any
/// validation error.
fn validate(fragment: &str) {
    let (device, _) = gpu_helper::gpu();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("validated shader"),
        source: wgpu::ShaderSource::Wgsl(compose_shader(fragment).into()),
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("{e}");
    }
}

#[test]
fn the_shaders_validate_with_pbr_lighting() {
    validate(BLINN_PHONG_WGSL);
    validate(
        "@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let view = normalize(scene.camera_position - in.world_pos);
    let s = material_surface(in, normalize(in.world_normal), view);
    var color = material_environment_light(s, scene.ambient);
    for (var i = 0u; i < scene.light_count; i++) {
        color += material_light(s, normalize(-lights[i].direction), lights[i].color);
    }
    return vec4(color, material_alpha(s));
}",
    );
}
