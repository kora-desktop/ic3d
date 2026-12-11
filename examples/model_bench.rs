//! Measure a model file the way a viewer uses it: load time, memory, the CPU
//! still, and frame times while orbiting, drawn offscreen on a headless device.
//!
//! ```text
//! cargo run --release --features model --example model_bench -- <file> [options]
//!   --frames N        frames to orbit (default 120)
//!   --size WxH        offscreen size (default 1920x1080)
//!   --no-still        skip the CPU still
//!   --no-gpu          skip the GPU frames
//!   --adapter-limits  ask for the adapter's limits, not wgpu's defaults
//!   --zoom F          start closer (F < 1) than the framed view
//!   --no-cull         draw every chunk, in view or not
//!   --lod             build levels of detail and draw each chunk at the
//!                     level the view needs
//!   --stream MIB      as a viewer opens a large model: a preview first, then
//!                     levels streamed in under a budget of MIB MiB
//! ```
//!
//! `<file>` may be `gen:N`: a generated terrain of N million triangles in 64
//! tiles, to measure scenes larger than any model at hand.
//!
//! Prints one JSON line. Linux only for the memory figures (`/proc/self/status`).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use ic3d::glam::{Mat3, Mat4, Vec3};
use ic3d::model::{raster, Format, Model, ModelPart};
use ic3d::wgpu;
use ic3d::{
    compose_shader, stream, DirectionalLight, InstanceData, LodMesh, LodView, Mesh, MeshBuffer,
    OrbitCamera, PipelineConfig, RenderPipeline3D, Scene, StreamBudget, Vertex, BLINN_PHONG_WGSL,
};

struct Args {
    path: PathBuf,
    frames: u32,
    size: (u32, u32),
    still: bool,
    gpu: bool,
    adapter_limits: bool,
    zoom: f32,
    cull: bool,
    lod: bool,
    stream: Option<u64>,
}

fn args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut out = Args {
        path: PathBuf::new(),
        frames: 120,
        size: (1920, 1080),
        still: true,
        gpu: true,
        adapter_limits: false,
        zoom: 1.0,
        cull: true,
        lod: false,
        stream: None,
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--frames" => out.frames = it.next().and_then(|v| v.parse().ok()).unwrap_or(120),
            "--size" => {
                let v = it.next().unwrap_or_default();
                let (w, h) = v.split_once('x').unwrap_or(("1920", "1080"));
                out.size = (w.parse().unwrap_or(1920), h.parse().unwrap_or(1080));
            }
            "--no-still" => out.still = false,
            "--no-gpu" => out.gpu = false,
            "--adapter-limits" => out.adapter_limits = true,
            "--zoom" => out.zoom = it.next().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            "--no-cull" => out.cull = false,
            "--lod" => out.lod = true,
            "--stream" => out.stream = it.next().and_then(|v| v.parse().ok()),
            _ => out.path = PathBuf::from(a),
        }
    }
    out
}

/// A field of `/proc/self/status` in MiB: `VmRSS` now, `VmHWM` the peak.
fn mib(field: &str) -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find(|l| l.starts_with(field))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|kb| kb.parse::<f64>().ok())
        .map_or(0.0, |kb| kb / 1024.0)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i]
}

fn device(adapter_limits: bool) -> Option<(wgpu::Device, wgpu::Queue, String)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok()?;
    let name = adapter.get_info().name;
    // A window's device asks for wgpu's default limits, as iced does.
    let required_limits = if adapter_limits {
        adapter.limits()
    } else {
        wgpu::Limits::default().using_resolution(adapter.limits())
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("model_bench"),
        required_limits,
        ..Default::default()
    }))
    .ok()?;
    Some((device, queue, name))
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args = args();
    let mut report = vec![format!("\"file\":{:?}", args.path.display().to_string())];

    let t = Instant::now();
    let generated = args.path.to_str().and_then(|p| p.strip_prefix("gen:"));
    let loaded = match generated {
        Some(millions) => Ok(terrain(millions.parse().unwrap_or(1.0))),
        None => Model::load(&args.path),
    };
    let model = match loaded {
        Ok(m) => m,
        Err(e) => {
            println!("{{{},\"error\":{:?}}}", report.join(","), e.to_string());
            return;
        }
    };
    report.push(format!("\"load_ms\":{:.0}", ms(t.elapsed())));
    let loaded = Instant::now();
    let stats = model.stats();
    report.push(format!(
        "\"vertices\":{},\"triangles\":{},\"parts\":{}",
        stats.vertices,
        stats.triangles,
        model.parts().len()
    ));
    report.push(format!("\"rss_after_load_mib\":{:.0}", mib("VmRSS")));

    // Levels come from the shared mesh: barycentric UVs unshare it.
    let lods = args.lod.then(|| {
        let t = Instant::now();
        let lods: Vec<LodMesh> = model.parts().iter().map(|p| p.mesh().lod()).collect();
        report.push(format!("\"lod_build_ms\":{:.0}", ms(t.elapsed())));
        report.push(format!(
            "\"lod_coarsest_triangles\":{}",
            lods.iter()
                .map(LodMesh::coarsest_triangle_count)
                .sum::<usize>()
        ));
        report.push(format!("\"rss_after_lod_mib\":{:.0}", mib("VmRSS")));
        lods
    });

    // Streaming starts from the shared mesh too.
    let shared = args.stream.is_some().then(|| model.clone());
    // A viewer keeps a copy with barycentric UVs for its wireframe.
    let t = Instant::now();
    let model = model.with_barycentric_uv();
    report.push(format!("\"barycentric_ms\":{:.0}", ms(t.elapsed())));

    if args.still {
        let options = raster::RasterOptions {
            width: 1280,
            height: 800,
            ..raster::RasterOptions::default()
        };
        let t = Instant::now();
        let _ = raster::thumbnail(&model, &options);
        report.push(format!("\"still_ms\":{:.0}", ms(t.elapsed())));
    }
    report.push(format!("\"rss_ready_mib\":{:.0}", mib("VmRSS")));

    if args.gpu {
        gpu_frames(
            &args,
            &model,
            shared.as_ref(),
            lods.as_deref(),
            loaded,
            &mut report,
        );
    }
    report.push(format!("\"peak_rss_mib\":{:.0}", mib("VmHWM")));
    println!("{{{}}}", report.join(","));
}

/// A rolling terrain of about `millions` million triangles in 8 × 8 tiles,
/// each an indexed grid.
fn terrain(millions: f64) -> Model {
    const TILES: usize = 8;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = ((millions * 1e6 / (TILES * TILES * 2) as f64).sqrt() as usize).max(2);
    let tile_size = 10.0_f32;
    let height =
        |x: f32, z: f32| (x * 0.9).sin() * (z * 0.7).cos() * 0.8 + (x * 4.1 + z * 3.3).sin() * 0.08;
    let mut parts = Vec::new();
    for tz in 0..TILES {
        for tx in 0..TILES {
            let mut vertices = Vec::with_capacity((n + 1) * (n + 1));
            #[allow(clippy::cast_precision_loss)]
            for j in 0..=n {
                for i in 0..=n {
                    let x = (tx as f32 + i as f32 / n as f32) * tile_size;
                    let z = (tz as f32 + j as f32 / n as f32) * tile_size;
                    let e = 1e-3;
                    let normal = Vec3::new(
                        height(x - e, z) - height(x + e, z),
                        2.0 * e,
                        height(x, z - e) - height(x, z + e),
                    )
                    .normalize();
                    vertices.push(Vertex {
                        pos: [x, height(x, z), z],
                        normal: normal.into(),
                        uv: [i as f32 / n as f32, j as f32 / n as f32],
                    });
                }
            }
            let mut indices = Vec::with_capacity(n * n * 6);
            #[allow(clippy::cast_possible_truncation)]
            for j in 0..n {
                for i in 0..n {
                    let a = (j * (n + 1) + i) as u32;
                    let b = a + 1;
                    let c = a + (n + 1) as u32;
                    let d = c + 1;
                    indices.extend([a, c, b, b, c, d]);
                }
            }
            let count = vertices.len();
            let mesh = Mesh::indexed(vertices, indices, format!("tile {tx},{tz}"));
            parts.push(ModelPart::new(mesh, None, None, count));
        }
    }
    Model::new(Format::Obj, parts, Vec::new(), Vec::new(), Vec::new())
}

/// Previews of `model`'s parts, sharing about 131,072 triangles by size.
fn previews(model: &Model) -> Vec<Mesh> {
    let total: usize = model
        .parts()
        .iter()
        .map(|p| p.mesh().triangle_count())
        .sum();
    model
        .parts()
        .iter()
        .map(|p| {
            let share = (1 << 17) * p.mesh().triangle_count() / total.max(1);
            p.mesh().preview(share.max(64))
        })
        .collect()
}

#[allow(clippy::too_many_lines)]
fn gpu_frames(
    args: &Args,
    model: &Model,
    shared: Option<&Model>,
    lods: Option<&[LodMesh]>,
    loaded: Instant,
    report: &mut Vec<String>,
) {
    let Some((device, queue, adapter)) = device(args.adapter_limits) else {
        report.push("\"gpu\":\"no Vulkan adapter\"".into());
        return;
    };
    report.push(format!("\"adapter\":{adapter:?}"));
    report.push(format!(
        "\"max_buffer_mib\":{}",
        device.limits().max_buffer_size >> 20
    ));
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let (w, h) = args.size;
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("model_bench target"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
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
    let mut pipeline = RenderPipeline3D::new(
        &device,
        format,
        &compose_shader(BLINN_PHONG_WGSL),
        PipelineConfig::default(),
    );

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let t = Instant::now();
    let budget = args
        .stream
        .map(|mib| StreamBudget::new(mib << 20, 48 << 20));
    let mut meshes: Vec<MeshBuffer> = match lods {
        Some(lods) => lods.iter().map(|l| l.upload(&device)).collect(),
        None if budget.is_some() => {
            let t = Instant::now();
            let previews = previews(shared.unwrap_or(model));
            report.push(format!("\"preview_ms\":{:.0}", ms(t.elapsed())));
            previews.iter().map(|m| m.upload(&device)).collect()
        }
        None => model
            .parts()
            .iter()
            .map(|p| p.mesh().upload(&device))
            .collect(),
    };
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let upload = t.elapsed();
    if let Some(e) = pollster::block_on(scope.pop()) {
        let first = e.to_string().lines().next().unwrap_or_default().to_string();
        report.push(format!("\"gpu_error\":{first:?}"));
        return;
    }
    let bytes: u64 = model
        .parts()
        .iter()
        .map(|p| std::mem::size_of_val(p.mesh().vertices()) as u64)
        .sum();
    report.push(format!("\"upload_ms\":{:.0}", ms(upload)));
    report.push(format!(
        "\"chunks\":{}",
        meshes.iter().map(MeshBuffer::chunk_count).sum::<usize>()
    ));
    report.push(format!("\"gpu_geometry_mib\":{}", bytes >> 20));

    let bounds = model.bounds();
    let mut camera = OrbitCamera::new().framing(bounds.center(), bounds.radius());
    camera.zoom(args.zoom);
    #[allow(clippy::cast_precision_loss)]
    let aspect = w as f32 / h as f32;
    #[allow(clippy::cast_precision_loss)]
    let step = std::f32::consts::TAU / args.frames.max(1) as f32;
    let mut cpu = Vec::new();
    let mut frame = Vec::new();
    let mut drawn = Vec::new();
    let mut triangles = Vec::new();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut resident_max = 0_u64;
    let mut uploaded = 0_u64;
    let mut refined_frame = None;
    for index in 0..args.frames {
        if index == 1 {
            if let Some(budget) = &budget {
                // A viewer builds these on a worker, drawing the preview meanwhile.
                let t = Instant::now();
                let source = shared.unwrap_or(model);
                let lods: Vec<LodMesh> = source.parts().iter().map(|p| p.mesh().lod()).collect();
                report.push(format!("\"lod_build_ms\":{:.0}", ms(t.elapsed())));
                meshes = lods.iter().map(|l| l.upload_streaming(&device)).collect();
                report.push(format!(
                    "\"budget_mib\":{},\"coarse_shown_ms\":{:.0}",
                    budget.resident_bytes() >> 20,
                    ms(loaded.elapsed())
                ));
            }
        }
        let t = Instant::now();
        // The per-frame work a viewer does: transforms, instances, uniforms.
        let transforms = model.part_transforms(None);
        let instances: Vec<InstanceData> = model
            .parts()
            .iter()
            .zip(&transforms)
            .map(|(part, m)| InstanceData {
                model: m.to_cols_array_2d(),
                normal_mat: Mat3::from_mat4(*m).inverse().transpose().to_cols_array_2d(),
                _pad: [0.0; 3],
                material: model.material_of(part).to_instance_material(),
            })
            .collect();
        let eye = camera.eye();
        let forward = (camera.target() - eye).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let radius = bounds.radius().max(1e-3);
        let sun = DirectionalLight::new(
            (forward - right * 0.5 - Vec3::Y * 0.8).normalize_or_zero(),
            bounds.center(),
            radius * 2.0,
            radius * 6.0,
        );
        #[allow(clippy::cast_precision_loss)]
        let scene = Scene::new(&camera.camera(aspect))
            .light(&sun)
            .ambient(0.3)
            .screen_size(w as f32, h as f32)
            .build();
        pipeline.prepare_scene(&device, &queue, (w, h), &scene, &instances);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        // As the scene widget does: every chunk casts shadows, chunks in view draw.
        let view_projection = Mat4::from_cols_array_2d(&scene.uniforms.view_projection);
        #[allow(clippy::cast_precision_loss)]
        let lod_view = LodView::new(view_projection, eye, h as f32).cull(args.cull);
        if let Some(budget) = &budget {
            let models: Vec<Vec<Mat4>> = transforms.iter().map(|t| vec![*t]).collect();
            let stats = stream(&device, &mut meshes, &models, &lod_view, budget);
            resident_max = resident_max.max(stats.resident_bytes);
            uploaded += stats.uploaded_bytes;
            if index > 0 && stats.pending == 0 && refined_frame.is_none() {
                refined_frame = Some(index);
            }
        }
        let mut casters = Vec::new();
        let mut draws = Vec::new();
        #[allow(clippy::cast_possible_truncation)]
        for (i, (m, t)) in meshes.iter().zip(&transforms).enumerate() {
            let range = i as u32..i as u32 + 1;
            if lods.is_some() || budget.is_some() {
                casters.extend(pipeline.draw_lod(m, range.clone(), &lod_view.cull(false), &[*t]));
                draws.extend(pipeline.draw_lod(m, range, &lod_view, &[*t]));
                continue;
            }
            casters.extend(pipeline.draw_all(m, range.clone()));
            if args.cull {
                draws.extend(pipeline.draw_visible(m, range, view_projection, &[*t]));
            } else {
                draws.extend(pipeline.draw_all(m, range));
            }
        }
        drawn.push(draws.len());
        triangles.push(
            draws
                .iter()
                .map(|d| d.vertex_count as usize / 3)
                .sum::<usize>(),
        );
        pipeline.render_with_casters(&mut encoder, &view, (0, 0, w, h), &casters, &draws, None);
        drop((casters, draws));
        cpu.push(ms(t.elapsed()));
        queue.submit([encoder.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        frame.push(ms(t.elapsed()));
        if index == 0 && budget.is_some() {
            report.push(format!("\"first_display_ms\":{:.0}", ms(loaded.elapsed())));
        }
        camera.orbit(step, 0.0);
    }
    if let Some(e) = pollster::block_on(scope.pop()) {
        let first = e.to_string().lines().next().unwrap_or_default().to_string();
        report.push(format!("\"gpu_error\":{first:?}"));
        return;
    }
    // The first frame builds pipelines and shadow maps; leave it out.
    let first = frame.first().copied().unwrap_or(0.0);
    let mut sorted: Vec<f64> = frame.iter().skip(1).copied().collect();
    sorted.sort_by(f64::total_cmp);
    let mut cpu_sorted: Vec<f64> = cpu.iter().skip(1).copied().collect();
    cpu_sorted.sort_by(f64::total_cmp);
    report.push(format!("\"first_frame_ms\":{first:.1}"));
    if budget.is_some() {
        report.push(format!(
            "\"resident_max_mib\":{},\"streamed_mib\":{},\"refined_frame\":{}",
            resident_max >> 20,
            uploaded >> 20,
            refined_frame.map_or(-1, i64::from)
        ));
    }
    report.push(format!(
        "\"chunks_drawn_min\":{},\"chunks_drawn_max\":{}",
        drawn.iter().min().unwrap_or(&0),
        drawn.iter().max().unwrap_or(&0)
    ));
    triangles.sort_unstable();
    report.push(format!(
        "\"triangles_drawn_p50\":{},\"triangles_drawn_max\":{}",
        triangles.get(triangles.len() / 2).unwrap_or(&0),
        triangles.last().unwrap_or(&0)
    ));
    report.push(format!(
        "\"frame_ms_p50\":{:.2},\"frame_ms_p95\":{:.2},\"cpu_ms_p50\":{:.2}",
        percentile(&sorted, 0.5),
        percentile(&sorted, 0.95),
        percentile(&cpu_sorted, 0.5)
    ));
}
