//! GPU stills of the fixture models against the CPU rasteriser's: the two
//! paths shade alike, so their pictures differ only at edges and by filtering.
#![cfg(feature = "model")]

#[path = "gpu_helper.rs"]
mod gpu_helper;

use ic3d::model::raster::{self, RasterOptions};
use ic3d::model::{GpuRaster, Model};
use std::path::Path;

const SIZE: u32 = 96;

/// The mean difference per channel, 0 to 255, between the GPU and CPU stills.
fn gpu_against_cpu(name: &str) -> f32 {
    let (device, queue) = gpu_helper::gpu();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/models")
        .join(name);
    let model = Model::load(&path).expect("the fixture loads");
    let options = RasterOptions {
        width: SIZE,
        height: SIZE,
        background: [96, 96, 96, 255],
        ..RasterOptions::default()
    };
    // msaa 1: lavapipe in CI crashes on 4x.
    let mut gpu = GpuRaster::new(&device, &options, 1);
    let ours = gpu.thumbnail(&device, &queue, &model);
    let cpu = raster::thumbnail(&model, &options);
    assert_eq!(ours.len(), cpu.len());
    let sum: u64 = ours
        .iter()
        .zip(&cpu)
        .enumerate()
        .filter(|(i, _)| i % 4 != 3)
        .map(|(_, (a, b))| u64::from(a.abs_diff(*b)))
        .sum();
    #[allow(clippy::cast_precision_loss)]
    let mean = sum as f32 / (SIZE * SIZE * 3) as f32;
    mean
}

#[test]
fn textured_obj_matches_the_cpu_still() {
    let d = gpu_against_cpu("textured.obj");
    assert!(d < 6.0, "mean difference {d}");
}

#[test]
fn gltf_features_match_the_cpu_still() {
    let d = gpu_against_cpu("features.gltf");
    assert!(d < 6.0, "mean difference {d}");
}

#[test]
fn material_extensions_match_the_cpu_still() {
    let d = gpu_against_cpu("extensions.gltf");
    assert!(d < 6.0, "mean difference {d}");
}

#[test]
fn coloured_ply_matches_the_cpu_still() {
    let d = gpu_against_cpu("tetra.ply");
    assert!(d < 6.0, "mean difference {d}");
}
