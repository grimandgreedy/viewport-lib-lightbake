//! Cleanup for a baked lightmap atlas: a guided denoiser, and edge dilation to
//! pad chart borders.
//!
//! A path-traced bake is noisy at practical sample counts, and its charts leave
//! empty texels around their borders that show up as dark seams once the atlas
//! is bilinearly sampled. [`denoise`] smooths the noise while keeping geometric
//! edges, guided by the same per-texel world position and normal the bake used;
//! [`dilate`] grows each chart outward into the empty gutter so sampling at a
//! chart edge never reads a black texel. [`clean`] runs both.
//!
//! All atlases here are row-major `width * height` `[r, g, b, coverage]`, with
//! `coverage > 0.5` marking a baked texel (matching the bake's output). Only
//! `rgb` is filtered; coverage is preserved.
//!
//! This handles the visible chart-border seam by padding. Reconciling the two
//! sides of a seam that are adjacent on the surface but far apart in the atlas
//! (a least-squares seam solve) is a separate, heavier step not done here.

/// Guided-denoise controls. [`DenoiseParams::default`] is a reasonable starting
/// point for a lightmap baked at a few hundred samples.
#[derive(Clone, Copy, Debug)]
pub struct DenoiseParams {
    /// Number of a-trous passes. Each pass doubles the tap spacing, so more
    /// passes filter over a wider radius. 0 leaves the atlas unchanged.
    pub iterations: u32,
    /// Normal edge-stopping exponent. Higher keeps filtering inside flatter
    /// regions and stops it harder across a normal change.
    pub normal_sigma: f32,
    /// Position edge-stopping width, in multiples of the atlas' own texel
    /// world-size (estimated from the guide). Higher blurs across larger
    /// world-space gaps.
    pub depth_sigma: f32,
}

impl Default for DenoiseParams {
    fn default() -> Self {
        DenoiseParams {
            iterations: 5,
            normal_sigma: 32.0,
            depth_sigma: 4.0,
        }
    }
}

/// Edge-aware a-trous denoise of a baked radiance atlas, guided by the per-texel
/// world position and normal from the bake's texel G-buffer.
///
/// `radiance`, `world_pos`, and `world_normal` are index-parallel, row-major
/// `width * height`. Empty texels (coverage `<= 0.5`) are left untouched and are
/// not read as neighbours. Returns a new atlas; the input is not modified.
pub fn denoise(
    radiance: &[[f32; 4]],
    world_pos: &[[f32; 4]],
    world_normal: &[[f32; 4]],
    width: u32,
    height: u32,
    params: &DenoiseParams,
) -> Vec<[f32; 4]> {
    let n = (width as usize) * (height as usize);
    if radiance.len() != n || world_pos.len() != n || world_normal.len() != n {
        return radiance.to_vec();
    }
    let w = width as i32;
    let h = height as i32;

    // Position weight is scaled by the atlas' own texel spacing so the same
    // params work at any scene scale.
    let texel_size = estimate_texel_world_size(world_pos, width, height).max(1e-6);
    let depth_denom = 2.0 * (params.depth_sigma * texel_size).powi(2).max(1e-12);

    // B3-spline a-trous kernel (5 taps per axis).
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

    let mut src = radiance.to_vec();
    let mut dst = src.clone();
    for pass in 0..params.iterations {
        let step = 1i32 << pass;
        for y in 0..h {
            for x in 0..w {
                let ci = (y * w + x) as usize;
                if src[ci][3] <= 0.5 {
                    dst[ci] = src[ci];
                    continue;
                }
                let cn = normalize3(xyz(world_normal[ci]));
                let cp = xyz(world_pos[ci]);
                let mut acc = [0.0f32; 3];
                let mut wsum = 0.0f32;
                for (ky, dk) in K.iter().enumerate() {
                    let sy = y + (ky as i32 - 2) * step;
                    if sy < 0 || sy >= h {
                        continue;
                    }
                    for (kx, dj) in K.iter().enumerate() {
                        let sx = x + (kx as i32 - 2) * step;
                        if sx < 0 || sx >= w {
                            continue;
                        }
                        let si = (sy * w + sx) as usize;
                        if src[si][3] <= 0.5 {
                            continue;
                        }
                        let nn = normalize3(xyz(world_normal[si]));
                        let ndot = dot3(cn, nn).max(0.0);
                        let nw = ndot.powf(params.normal_sigma);
                        let dp = sub3(xyz(world_pos[si]), cp);
                        let pw = (-dot3(dp, dp) / depth_denom).exp();
                        let weight = dk * dj * nw * pw;
                        acc[0] += src[si][0] * weight;
                        acc[1] += src[si][1] * weight;
                        acc[2] += src[si][2] * weight;
                        wsum += weight;
                    }
                }
                if wsum > 0.0 {
                    dst[ci] = [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, src[ci][3]];
                } else {
                    dst[ci] = src[ci];
                }
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }
    src
}

/// Grow every chart outward by `iterations` texels, filling empty texels next to
/// covered ones with the average of their covered neighbours.
///
/// This pads chart borders so bilinear sampling at a chart edge reads baked
/// colour instead of the black gutter. Filled texels are marked covered so the
/// next round can grow further. Returns a new atlas.
pub fn dilate(radiance: &[[f32; 4]], width: u32, height: u32, iterations: u32) -> Vec<[f32; 4]> {
    let n = (width as usize) * (height as usize);
    if radiance.len() != n {
        return radiance.to_vec();
    }
    let w = width as i32;
    let h = height as i32;
    let mut cur = radiance.to_vec();
    for _ in 0..iterations {
        let mut next = cur.clone();
        for y in 0..h {
            for x in 0..w {
                let ci = (y * w + x) as usize;
                if cur[ci][3] > 0.5 {
                    continue;
                }
                let mut acc = [0.0f32; 3];
                let mut count = 0.0f32;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let (sx, sy) = (x + dx, y + dy);
                        if sx < 0 || sx >= w || sy < 0 || sy >= h {
                            continue;
                        }
                        let si = (sy * w + sx) as usize;
                        if cur[si][3] > 0.5 {
                            acc[0] += cur[si][0];
                            acc[1] += cur[si][1];
                            acc[2] += cur[si][2];
                            count += 1.0;
                        }
                    }
                }
                if count > 0.0 {
                    next[ci] = [acc[0] / count, acc[1] / count, acc[2] / count, 1.0];
                }
            }
        }
        cur = next;
    }
    cur
}

/// Denoise then dilate: the usual post-bake cleanup. `dilation` is the number of
/// gutter texels to pad (2 to 4 is typical).
pub fn clean(
    radiance: &[[f32; 4]],
    world_pos: &[[f32; 4]],
    world_normal: &[[f32; 4]],
    width: u32,
    height: u32,
    params: &DenoiseParams,
    dilation: u32,
) -> Vec<[f32; 4]> {
    let denoised = denoise(radiance, world_pos, world_normal, width, height, params);
    dilate(&denoised, width, height, dilation)
}

/// Median world-space distance between horizontally or vertically adjacent
/// covered texels : the atlas' effective texel size, used to scale the
/// position weight. Falls back to 1.0 when there are too few covered pairs.
fn estimate_texel_world_size(world_pos: &[[f32; 4]], width: u32, height: u32) -> f32 {
    let w = width as i32;
    let h = height as i32;
    let mut dists = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let ci = (y * w + x) as usize;
            if world_pos[ci][3] <= 0.5 {
                continue;
            }
            let cp = xyz(world_pos[ci]);
            for (dx, dy) in [(1, 0), (0, 1)] {
                let (sx, sy) = (x + dx, y + dy);
                if sx >= w || sy >= h {
                    continue;
                }
                let si = (sy * w + sx) as usize;
                if world_pos[si][3] <= 0.5 {
                    continue;
                }
                let d = sub3(xyz(world_pos[si]), cp);
                dists.push(dot3(d, d).sqrt());
            }
        }
    }
    if dists.len() < 4 {
        return 1.0;
    }
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    dists[dists.len() / 2].max(1e-6)
}

fn xyz(v: [f32; 4]) -> [f32; 3] {
    [v[0], v[1], v[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt();
    if len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}
