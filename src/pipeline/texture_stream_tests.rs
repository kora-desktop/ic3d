use super::*;

/// A 1024-texel image's chain: mip `l` costs 4^(10-l) × 4 bytes.
fn bytes(_: usize, level: u32) -> u64 {
    (level..=10).map(|l| 4_u64 << (2 * (10 - l))).sum()
}

fn slot(resident: u32, target: u32, pixels: f32) -> Slot {
    Slot {
        resident,
        target,
        pixels,
    }
}

#[test]
fn wanted_level_matches_texels_to_pixels() {
    assert_eq!(wanted_level(1024, 2048.0, 11), 0);
    assert_eq!(wanted_level(1024, 1024.0, 11), 0);
    assert_eq!(wanted_level(1024, 300.0, 11), 1);
    assert_eq!(wanted_level(1024, 1.0, 11), 10);
}

#[test]
fn refines_one_mip_a_frame() {
    let big = TextureBudget::new(u64::MAX, u64::MAX);
    assert_eq!(plan(&[slot(4, 0, 900.0)], bytes, &big), vec![3]);
}

#[test]
fn drops_detail_no_one_needs() {
    let big = TextureBudget::new(u64::MAX, u64::MAX);
    assert_eq!(plan(&[slot(0, 4, 0.0)], bytes, &big), vec![4]);
}

#[test]
fn largest_on_screen_refines_first_under_the_cap() {
    let cap = TextureBudget::new(u64::MAX, bytes(0, 3) + 1);
    let next = plan(&[slot(4, 0, 100.0), slot(4, 0, 800.0)], bytes, &cap);
    assert_eq!(next, vec![4, 3]);
}

#[test]
fn always_uploads_something() {
    let tiny = TextureBudget::new(u64::MAX, 1);
    assert_eq!(plan(&[slot(1, 0, 1.0)], bytes, &tiny), vec![0]);
}

#[test]
fn stays_within_the_resident_budget() {
    let budget = TextureBudget::new(2 * bytes(0, 4) + 1, u64::MAX);
    let next = plan(&[slot(4, 0, 10.0), slot(4, 0, 20.0)], bytes, &budget);
    let total: u64 = next.iter().map(|&l| bytes(0, l)).sum();
    assert!(total <= budget.resident_bytes());
    assert_eq!(next, vec![4, 4]);
}
