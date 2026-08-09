use viewport_lib_lightbake::denoise::{DenoiseParams, denoise, dilate};

/// A flat covered atlas laid out on a regular grid (all coplanar, one normal),
/// so the guide never blocks the filter. Positions use `spacing` world units.
fn flat_grid(w: u32, h: u32, spacing: f32) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    for y in 0..h {
        for x in 0..w {
            pos.push([x as f32 * spacing, y as f32 * spacing, 0.0, 1.0]);
            nrm.push([0.0, 0.0, 1.0, 0.0]);
        }
    }
    (pos, nrm)
}

fn variance(atlas: &[[f32; 4]]) -> f64 {
    let covered: Vec<f64> = atlas
        .iter()
        .filter(|p| p[3] > 0.5)
        .map(|p| p[0] as f64)
        .collect();
    let n = covered.len() as f64;
    let mean = covered.iter().sum::<f64>() / n;
    covered.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n
}

fn mean(atlas: &[[f32; 4]]) -> f64 {
    let covered: Vec<f64> = atlas
        .iter()
        .filter(|p| p[3] > 0.5)
        .map(|p| p[0] as f64)
        .collect();
    covered.iter().sum::<f64>() / covered.len() as f64
}

#[test]
fn denoise_smooths_noise_and_keeps_the_mean() {
    let (w, h) = (32u32, 32u32);
    let (pos, nrm) = flat_grid(w, h, 0.05);
    // A constant field plus a high-frequency checkerboard (zero-mean noise).
    let mut atlas = vec![[0.0f32; 4]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let sign = if (x + y) % 2 == 0 { 1.0 } else { -1.0 };
            let v = 1.0 + 0.5 * sign;
            atlas[(y * w + x) as usize] = [v, v, v, 1.0];
        }
    }
    let before_var = variance(&atlas);
    let before_mean = mean(&atlas);

    let out = denoise(&atlas, &pos, &nrm, w, h, &DenoiseParams::default());
    let after_var = variance(&out);
    let after_mean = mean(&out);

    assert!(
        after_var < before_var * 0.1,
        "variance should drop sharply: {before_var} -> {after_var}"
    );
    assert!(
        (after_mean - before_mean).abs() < 0.05,
        "mean should be preserved: {before_mean} -> {after_mean}"
    );
}

#[test]
fn denoise_keeps_edges_between_normals() {
    // Two halves with opposite normals: the filter must not blend across them.
    let (w, h) = (16u32, 16u32);
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut atlas = vec![[0.0f32; 4]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            pos.push([x as f32 * 0.05, y as f32 * 0.05, 0.0, 1.0]);
            let left = x < w / 2;
            nrm.push(if left {
                [0.0, 0.0, 1.0, 0.0]
            } else {
                [0.0, 0.0, -1.0, 0.0]
            });
            let v = if left { 1.0 } else { 4.0 };
            atlas[(y * w + x) as usize] = [v, v, v, 1.0];
        }
    }
    let out = denoise(&atlas, &pos, &nrm, w, h, &DenoiseParams::default());
    // Column just left of the seam stays near 1, just right stays near 4.
    let l = out[(8 * w + (w / 2 - 1)) as usize][0];
    let r = out[(8 * w + (w / 2)) as usize][0];
    assert!(l < 1.5, "left side bled across the normal edge: {l}");
    assert!(r > 3.5, "right side bled across the normal edge: {r}");
}

#[test]
fn dilate_fills_the_gutter() {
    // A 4x4 covered block centred in an empty 12x12 atlas.
    let (w, h) = (12u32, 12u32);
    let mut atlas = vec![[0.0f32, 0.0, 0.0, 0.0]; (w * h) as usize];
    for y in 4..8 {
        for x in 4..8 {
            atlas[(y * w + x) as usize] = [0.5, 0.25, 0.1, 1.0];
        }
    }
    let out = dilate(&atlas, w, h, 1);
    // A texel just outside the block is now covered with the block colour.
    let edge = out[(4 * w + 3) as usize];
    assert!(edge[3] > 0.5, "gutter texel should be filled");
    assert!(
        (edge[0] - 0.5).abs() < 1e-4 && (edge[1] - 0.25).abs() < 1e-4,
        "filled colour should match the block: {edge:?}"
    );
    // A texel two rings out is still empty after one iteration.
    assert!(out[(4 * w + 1) as usize][3] <= 0.5);
}

#[test]
fn denoise_leaves_empty_texels_empty() {
    let (w, h) = (8u32, 8u32);
    let (mut pos, nrm) = flat_grid(w, h, 0.05);
    let mut atlas = vec![[1.0f32, 1.0, 1.0, 1.0]; (w * h) as usize];
    // Punch a hole.
    atlas[(3 * w + 3) as usize] = [0.0, 0.0, 0.0, 0.0];
    pos[(3 * w + 3) as usize][3] = 0.0;
    let out = denoise(&atlas, &pos, &nrm, w, h, &DenoiseParams::default());
    assert_eq!(out[(3 * w + 3) as usize][3], 0.0);
    assert_eq!(out[(3 * w + 3) as usize][0], 0.0);
}
