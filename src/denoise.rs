//! Cleanup for a baked lightmap atlas: a guided denoiser, and edge dilation to
//! pad chart borders.
//!
//! A path-traced bake is noisy at practical sample counts, and its charts leave
//! empty texels around their borders that show up as dark seams once the atlas
//! is bilinearly sampled. [`denoise`] smooths the noise while keeping geometric
//! edges, guided by the same per-texel world position and normal the bake used,
//! and keeps lighting edges (shadows, contact shading) by also stopping at
//! changes in brightness;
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

/// Guided-denoise controls. [`DenoiseParams::default`] suits bakes of about 16
/// samples and up: against a 1024-sample reference it lands about as close at
/// 16 samples as at 64.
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
    /// Colour edge-stopping width: how different a neighbour's brightness may
    /// be, relative to the two texels' mean, before it stops contributing.
    /// Halved on every pass, so the wide later passes only average texels that
    /// already agree, which keeps shadow edges and contact shading that the
    /// position and normal guides cannot see. Brightness is compared through a
    /// 3x3 average, so a lone noisy texel is still smoothed rather than kept as
    /// a speck. 0 turns the term off, which blurs lighting edges at the wider
    /// passes.
    pub colour_sigma: f32,
}

impl Default for DenoiseParams {
    fn default() -> Self {
        DenoiseParams {
            iterations: 5,
            normal_sigma: 32.0,
            depth_sigma: 4.0,
            colour_sigma: 0.25,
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

    // Guides, normalised once rather than per tap.
    let normals: Vec<[f32; 3]> = world_normal.iter().map(|v| normalize3(xyz(*v))).collect();
    let positions: Vec<[f32; 3]> = world_pos.iter().map(|v| xyz(*v)).collect();

    let mut src = radiance.to_vec();
    let mut dst = src.clone();
    let row = width as usize;
    for pass in 0..params.iterations {
        let step = 1i32 << pass;
        let colour_sigma = params.colour_sigma / (1u32 << pass) as f32;
        let colour_denom = 2.0 * colour_sigma * colour_sigma;
        let src_ref = &src;
        // Colour weights compare a 3x3 average of luminance, not the texels
        // themselves: a lone noisy texel then looks like its neighbours and is
        // smoothed away, while a real edge, many texels long, still stops the
        // filter. The texels averaged are the unsmoothed ones.
        let mut guide = vec![0.0f32; n];
        if colour_denom > 0.0 {
            crate::par::for_blocks(&mut guide, row * 32, |first, out| {
                for (k, g) in out.iter_mut().enumerate() {
                    let ci = first + k;
                    if src_ref[ci][3] <= 0.5 {
                        continue;
                    }
                    let (x, y) = ((ci % row) as i32, (ci / row) as i32);
                    let (mut sum, mut count) = (0.0f32, 0.0f32);
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let (sx, sy) = (x + dx, y + dy);
                            if sx < 0 || sy < 0 || sx >= w || sy >= h {
                                continue;
                            }
                            let si = (sy * w + sx) as usize;
                            if src_ref[si][3] > 0.5 {
                                sum += luminance(src_ref[si]);
                                count += 1.0;
                            }
                        }
                    }
                    *g = sum / count;
                }
            });
        }
        let guide = &guide;
        // Rows are independent within a pass; filter blocks of rows in parallel.
        crate::par::for_blocks(&mut dst, row * 16, |first, out| {
            for (k, d) in out.iter_mut().enumerate() {
                let ci = first + k;
                let (x, y) = ((ci % row) as i32, (ci / row) as i32);
                if src_ref[ci][3] <= 0.5 {
                    *d = src_ref[ci];
                    continue;
                }
                let cn = normals[ci];
                let cp = positions[ci];
                let cl = guide[ci];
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
                        let s = src_ref[si];
                        if s[3] <= 0.5 {
                            continue;
                        }
                        let ndot = dot3(cn, normals[si]).max(0.0);
                        let nw = ndot.powf(params.normal_sigma);
                        let dp = sub3(positions[si], cp);
                        let pw = (-dot3(dp, dp) / depth_denom).exp();
                        let mut weight = dk * dj * nw * pw;
                        if colour_denom > 0.0 {
                            let sl = guide[si];
                            let rel = (sl - cl) / (0.5 * (sl + cl) + 1e-4);
                            weight *= (-rel * rel / colour_denom).exp();
                        }
                        acc[0] += s[0] * weight;
                        acc[1] += s[1] * weight;
                        acc[2] += s[2] * weight;
                        wsum += weight;
                    }
                }
                *d = if wsum > 0.0 {
                    [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, src_ref[ci][3]]
                } else {
                    src_ref[ci]
                };
            }
        });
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
    let row = width as usize;
    let mut cur = radiance.to_vec();
    let mut next = cur.clone();
    for _ in 0..iterations {
        let cur_ref = &cur;
        crate::par::for_blocks(&mut next, row * 32, |first, out| {
            for (k, d) in out.iter_mut().enumerate() {
                let ci = first + k;
                *d = cur_ref[ci];
                if cur_ref[ci][3] > 0.5 {
                    continue;
                }
                let (x, y) = ((ci % row) as i32, (ci / row) as i32);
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
                        if cur_ref[si][3] > 0.5 {
                            acc[0] += cur_ref[si][0];
                            acc[1] += cur_ref[si][1];
                            acc[2] += cur_ref[si][2];
                            count += 1.0;
                        }
                    }
                }
                if count > 0.0 {
                    *d = [acc[0] / count, acc[1] / count, acc[2] / count, 1.0];
                }
            }
        });
        std::mem::swap(&mut cur, &mut next);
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

fn luminance(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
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
