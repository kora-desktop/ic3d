//! The render tool `scripts/conformance.py` runs once per sample model.
//!
//! `render <model> <out.png> [<reference picture>]` reads the model as a viewer
//! does, draws its fitted still with the CPU rasteriser and prints one JSON line:
//! counts, what the file uses that is not drawn, and how close its colours are
//! to the reference picture. `sheet <out.png> <picture>[=<reference>]...` lays
//! the pictures out in numbered pages for a person to look over.
//! `compare <model> <out prefix>` draws the same still on the CPU and on the
//! GPU (headless Vulkan, no window) into `<prefix>-cpu.png` and
//! `<prefix>-gpu.png` and prints how far apart they are.

use ic3d::model::{raster, GpuRaster, Model};
use ic3d::wgpu;
use image::{imageops, Rgba, RgbaImage};
use std::path::Path;
use std::time::Instant;

const SIZE: u32 = 384;
const TILE: u32 = 192;
const PER_ROW: u32 = 5;
const ROWS: u32 = 8;
const BACKDROP: [u8; 4] = [96, 96, 96, 255];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("render") if args.len() >= 3 => render(&args[1], &args[2], args.get(3)),
        Some("sheet") if args.len() >= 2 => sheet(&args[1], &args[2..]),
        Some("compare") if args.len() >= 3 => compare(&args[1], &args[2]),
        _ => {
            eprintln!(
                "usage: render <model> <out.png> [<reference>] | sheet <out.png> <pictures>... \
                 | compare <model> <out prefix>"
            );
            std::process::exit(2);
        }
    }
}

fn render(model: &str, out: &str, reference: Option<&String>) {
    let start = Instant::now();
    let loaded = Model::load(Path::new(model));
    let load_ms = start.elapsed().as_millis();
    let model = match loaded {
        Ok(m) => m,
        Err(e) => {
            println!(
                "{}",
                json(&[
                    ("error", quote(&e.to_string())),
                    ("load_ms", load_ms.to_string())
                ])
            );
            return;
        }
    };
    let options = raster::RasterOptions {
        width: SIZE,
        height: SIZE,
        background: BACKDROP,
        ..raster::RasterOptions::default()
    };
    let start = Instant::now();
    let rgba = raster::thumbnail(&model, &options);
    let draw_ms = start.elapsed().as_millis();
    let picture = RgbaImage::from_raw(SIZE, SIZE, rgba).expect("the rasteriser's size");
    picture.save(out).expect("write the picture");

    let stats = model.stats();
    let mut fields = vec![
        ("load_ms", load_ms.to_string()),
        ("draw_ms", draw_ms.to_string()),
        ("parts", model.parts().len().to_string()),
        ("vertices", stats.vertices.to_string()),
        ("triangles", stats.triangles.to_string()),
        ("materials", stats.materials.to_string()),
        ("animations", stats.animations.to_string()),
        ("unsupported", list(model.unsupported())),
    ];
    if let Some(reference) = reference {
        if let Ok(theirs) = image::open(reference) {
            let score = similarity(&picture, &theirs.to_rgba8());
            fields.push(("similarity", format!("{score:.3}")));
            fields.push(("reference_picture", quote(reference)));
        }
    }
    println!("{}", json(&fields));
}

fn compare(model: &str, prefix: &str) {
    let model = match Model::load(Path::new(model)) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", json(&[("error", quote(&e.to_string()))]));
            return;
        }
    };
    let options = raster::RasterOptions {
        width: SIZE,
        height: SIZE,
        background: BACKDROP,
        ..raster::RasterOptions::default()
    };
    let start = Instant::now();
    let cpu = raster::thumbnail(&model, &options);
    let cpu_ms = start.elapsed().as_millis();
    let (device, queue) = gpu();
    let mut renderer = GpuRaster::new(&device, &options, 4);
    let start = Instant::now();
    let ours = renderer.thumbnail(&device, &queue, &model);
    let gpu_ms = start.elapsed().as_millis();
    let save = |rgba: Vec<u8>, name: &str| {
        RgbaImage::from_raw(SIZE, SIZE, rgba)
            .expect("the still's size")
            .save(format!("{prefix}-{name}.png"))
            .expect("write the picture");
    };
    let (mean, changed) = difference(&cpu, &ours);
    save(cpu, "cpu");
    save(ours, "gpu");
    println!(
        "{}",
        json(&[
            ("mean", format!("{mean:.2}")),
            ("changed", format!("{changed:.4}")),
            ("cpu_ms", cpu_ms.to_string()),
            ("gpu_ms", gpu_ms.to_string()),
        ])
    );
}

/// The mean difference per channel (0 to 255) and the share of pixels
/// whose largest channel differs by more than 24.
#[allow(clippy::cast_precision_loss)]
fn difference(a: &[u8], b: &[u8]) -> (f32, f32) {
    let mut sum = 0_u64;
    let mut changed = 0_u32;
    for (p, q) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let d: Vec<u8> = (0..3).map(|c| p[c].abs_diff(q[c])).collect();
        sum += d.iter().map(|&x| u64::from(x)).sum::<u64>();
        changed += u32::from(d.iter().any(|&x| x > 24));
    }
    let pixels = (a.len() / 4).max(1) as f32;
    (sum as f32 / pixels / 3.0, changed as f32 / pixels)
}

/// A headless Vulkan device on the fastest adapter.
fn gpu() -> (wgpu::Device, wgpu::Queue) {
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
    .expect("a Vulkan adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("model_conformance"),
        ..Default::default()
    }))
    .expect("a Vulkan device")
}

/// How alike the two pictures' colours are, 0 to 1: the overlap of their
/// foreground colour histograms. Angle and framing do not matter; a flat
/// colour where the reference has a texture, or a missing part, does.
fn similarity(ours: &RgbaImage, theirs: &RgbaImage) -> f32 {
    let a = histogram(ours, Some(BACKDROP));
    let b = histogram(theirs, None);
    a.iter().zip(&b).map(|(x, y)| x.min(*y)).sum()
}

fn histogram(picture: &RgbaImage, backdrop: Option<[u8; 4]>) -> Vec<f32> {
    let small = imageops::resize(picture, 128, 128, imageops::FilterType::Triangle);
    // A reference's background is the colour most of its border has.
    let back = backdrop.unwrap_or_else(|| border_colour(&small));
    let mut bins = vec![0.0_f32; 64];
    let mut n = 0.0;
    for p in small.pixels() {
        let d: i32 = (0..3)
            .map(|c| (i32::from(p[c]) - i32::from(back[c])).abs())
            .sum();
        if d < 24 || p[3] < 128 {
            continue;
        }
        let bin = usize::from(p[0] / 64) * 16 + usize::from(p[1] / 64) * 4 + usize::from(p[2] / 64);
        bins[bin] += 1.0;
        n += 1.0;
    }
    if n > 0.0 {
        bins.iter_mut().for_each(|b| *b /= n);
    }
    bins
}

fn border_colour(picture: &RgbaImage) -> [u8; 4] {
    let (w, h) = picture.dimensions();
    let mut counts = std::collections::HashMap::new();
    for x in 0..w {
        for y in [0, h - 1] {
            let p = picture.get_pixel(x, y);
            *counts.entry([p[0] / 8, p[1] / 8, p[2] / 8]).or_insert(0) += 1;
        }
    }
    let top = counts
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .map_or([0; 3], |(c, _)| c);
    [top[0] * 8 + 4, top[1] * 8 + 4, top[2] * 8 + 4, 255]
}

fn sheet(out: &str, pictures: &[String]) {
    let per_page = (PER_ROW * ROWS) as usize;
    for (page, chunk) in pictures.chunks(per_page).enumerate() {
        let rows = u32::try_from(chunk.len())
            .expect("a page")
            .div_ceil(PER_ROW);
        let mut canvas =
            RgbaImage::from_pixel(PER_ROW * TILE * 2, rows * TILE, Rgba([40, 40, 40, 255]));
        for (i, spec) in chunk.iter().enumerate() {
            let (ours, reference) = spec
                .split_once('=')
                .map_or((spec.as_str(), None), |(a, b)| (a, Some(b)));
            let index = u32::try_from(i).expect("a page index");
            let (x, y) = (index % PER_ROW * TILE * 2, index / PER_ROW * TILE);
            for (j, path) in [Some(ours), reference].into_iter().enumerate() {
                let Some(img) = path.and_then(|p| image::open(p).ok()) else {
                    continue;
                };
                let img = imageops::resize(
                    &img.to_rgba8(),
                    TILE - 4,
                    TILE - 4,
                    imageops::FilterType::Triangle,
                );
                let jx = u32::try_from(j).expect("two tiles");
                imageops::overlay(
                    &mut canvas,
                    &img,
                    i64::from(x + jx * TILE + 2),
                    i64::from(y + 2),
                );
            }
            number(&mut canvas, x + 4, y + 4, page * per_page + i + 1);
        }
        let name = out.replace(".png", &format!("-{:02}.png", page + 1));
        canvas.save(&name).expect("write the sheet");
        println!("{name}");
    }
}

/// Draw `n` in a 3×5 pixel font, four times as large, yellow on black.
fn number(canvas: &mut RgbaImage, x: u32, y: u32, n: usize) {
    const DIGITS: [u16; 10] = [
        0o75557, 0o26222, 0o71747, 0o71717, 0o55711, 0o74717, 0o74757, 0o71111, 0o75757, 0o75717,
    ];
    let text = n.to_string();
    let scale = 4;
    let width = u32::try_from(text.len()).expect("short") * 4 * scale + scale;
    for dy in 0..(5 * scale + 2 * scale) {
        for dx in 0..width {
            canvas.put_pixel(x + dx, y + dy, Rgba([0, 0, 0, 255]));
        }
    }
    for (k, ch) in text.bytes().enumerate() {
        let glyph = DIGITS[usize::from(ch - b'0')];
        let ox = x + scale + u32::try_from(k).expect("short") * 4 * scale;
        for row in 0..5_u32 {
            let bits = (glyph >> (3 * (4 - row))) & 0o7;
            for col in 0..3_u32 {
                if bits & (0b100 >> col) == 0 {
                    continue;
                }
                for sy in 0..scale {
                    for sx in 0..scale {
                        canvas.put_pixel(
                            ox + col * scale + sx,
                            y + scale + row * scale + sy,
                            Rgba([255, 220, 0, 255]),
                        );
                    }
                }
            }
        }
    }
}

fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn list(items: Vec<String>) -> String {
    let quoted: Vec<String> = items.iter().map(|s| quote(s)).collect();
    format!("[{}]", quoted.join(","))
}

fn json(fields: &[(&str, String)]) -> String {
    let body: Vec<String> = fields.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
    format!("{{{}}}", body.join(","))
}
