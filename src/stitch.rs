//! Least-squares seam stitching for a baked lightmap atlas.
//!
//! A chart cut splits one surface edge into two atlas edges that are baked
//! independently, so their texel values disagree slightly and the boundary shows
//! as a thin seam once the mesh is textured. [`stitch`] finds those edge pairs by
//! matching edges that coincide in object space but differ in UV (this catches
//! both chart cuts and a mesh's own periodic wrap), then solves for atlas texel
//! values
//! that make the two sides of every seam agree while staying close to the baked
//! values. The mismatch is redistributed into the charts instead of sitting on
//! the boundary, so the seam stops being visible.
//!
//! Run this on the denoised atlas, before dilation: it only moves covered texels,
//! and dilation then grows the corrected charts into the gutter as usual.

/// The unwrap data [`stitch`] needs to locate seams. All three are the unwrap
/// output arrays, index-parallel by output vertex for `positions`/`uv1`.
pub struct StitchGeometry<'a> {
    /// Object-space position per output vertex (the unwrap's `positions`). Seams
    /// are matched by position, not vertex id: two edges that coincide in space
    /// but differ in UV are the two sides of a seam. Matching on position catches
    /// both xatlas chart cuts and a mesh's own periodic wrap (where the closed
    /// surface meets at coincident but distinct vertices, e.g. a torus tube).
    pub positions: &'a [[f32; 3]],
    /// Lightmap UV per output vertex, normalised to `[0, 1]` (the unwrap's
    /// `uv1`).
    pub uv1: &'a [[f32; 2]],
    /// Triangle indices into the output vertex arrays (the unwrap's `indices`).
    pub indices: &'a [u32],
}

/// Seam-stitch controls. [`StitchParams::default`] stitches firmly, spreads the
/// correction smoothly into each chart, and stays anchored to the baked values.
#[derive(Clone, Copy, Debug)]
pub struct StitchParams {
    /// Conjugate-gradient iterations. The smoothness term couples the whole
    /// chart, so this needs more iterations than a purely local solve; 256 is a
    /// safe default for an atlas of this size.
    pub iterations: u32,
    /// How strongly the result is held to the baked values. Smaller stitches the
    /// seam harder (at the cost of drifting further from the bake); larger keeps
    /// closer to the bake.
    pub data_weight: f32,
    /// Smoothness of the correction field. The seam adjustment is spread across
    /// the chart as a smooth (Poisson-like) field rather than a local patch, so
    /// no gradient is left just inside the chart edge. Higher spreads it wider.
    pub smoothness: f32,
    /// How hard the two sides of a seam are pulled together, relative to the
    /// smoothness and data terms. Higher drives the residual seam step lower;
    /// combined with `smoothness` the correction still spreads smoothly instead
    /// of forming a ridge at the boundary.
    pub seam_weight: f32,
}

impl Default for StitchParams {
    fn default() -> Self {
        StitchParams {
            iterations: 400,
            data_weight: 0.01,
            smoothness: 1.0,
            seam_weight: 12.0,
        }
    }
}

/// One bilinear sample as a short list of `(texel_index, weight)` taps whose
/// weights sum to 1 over the covered texels it touched.
type Tap = Vec<(usize, f32)>;

/// A seam constraint: two bilinear samples (one per side of the seam) that should
/// evaluate to the same radiance. Stored as the combined sparse row
/// `side_a - side_b`.
struct SeamRow {
    entries: Vec<(usize, f32)>,
}

/// What one [`stitch_with_stats`] call solved, for profiling and tuning.
/// Everything is zero when there was nothing to solve (no seams, or a size
/// mismatch).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StitchStats {
    /// Unknowns in the solve: the covered texels.
    pub variables: usize,
    /// Seam constraint rows (bilinear sample pairs along the seams).
    pub seam_rows: usize,
    /// Conjugate-gradient iterations run, per colour channel.
    pub iterations: [u32; 3],
    /// Final residual norm relative to the starting one, per colour channel.
    pub residual: [f32; 3],
}

/// Stitch cross-chart seams in a baked radiance atlas.
///
/// `radiance` is row-major `width * height` `[r, g, b, coverage]`; only covered
/// texels (`coverage > 0.5`) are adjusted, and coverage is preserved. Returns a
/// new atlas. If the mesh has no chart seams (a single-chart unwrap), the input
/// is returned unchanged.
pub fn stitch(
    radiance: &[[f32; 4]],
    width: u32,
    height: u32,
    geom: &StitchGeometry,
    params: &StitchParams,
) -> Vec<[f32; 4]> {
    stitch_with_stats(radiance, width, height, geom, params).0
}

/// [`stitch`], also returning the size of the solve and how far it converged.
pub fn stitch_with_stats(
    radiance: &[[f32; 4]],
    width: u32,
    height: u32,
    geom: &StitchGeometry,
    params: &StitchParams,
) -> (Vec<[f32; 4]>, StitchStats) {
    let mut stats = StitchStats::default();
    let n = (width as usize) * (height as usize);
    if radiance.len() != n {
        return (radiance.to_vec(), stats);
    }
    let w = width as i32;
    let h = height as i32;
    let covered = |i: usize| radiance[i][3] > 0.5;

    // 1. Weld output vertices by object-space position, so coincident-but-distinct
    //    vertices (a chart cut, or a mesh's periodic wrap where the closed surface
    //    meets) get the same id. Quantise to a fraction of the bounding-box
    //    diagonal so the epsilon tracks the scene scale.
    let vkey = position_keys(geom.positions);

    // 2. Group triangle edges by their welded-vertex pair. Within a chart the two
    //    triangles of a shared edge reference the same UV; across a cut (or a wrap)
    //    the same welded edge shows up at a second UV location. So a welded edge
    //    with more than one distinct UV pair is a seam.
    use std::collections::HashMap;
    // key: (min vkey, max vkey) -> list of (uv at min-key end, uv at max-key end)
    let mut edges: HashMap<(u64, u64), Vec<([f32; 2], [f32; 2])>> = HashMap::new();
    for tri in geom.indices.chunks_exact(3) {
        for e in 0..3 {
            let ia = tri[e] as usize;
            let ib = tri[(e + 1) % 3] as usize;
            let (ka, kb) = (vkey[ia], vkey[ib]);
            if ka == kb {
                continue;
            }
            let (lo, hi, uv_lo, uv_hi) = if ka < kb {
                (ka, kb, geom.uv1[ia], geom.uv1[ib])
            } else {
                (kb, ka, geom.uv1[ib], geom.uv1[ia])
            };
            edges.entry((lo, hi)).or_default().push((uv_lo, uv_hi));
        }
    }

    // 2. Build seam constraint rows from edges that appear at two distinct UV
    //    locations (the two sides of a cut).
    let mut rows: Vec<SeamRow> = Vec::new();
    let sw = params.seam_weight.max(0.0); // per-sample seam weight
    for pairs in edges.values() {
        // Distinct UV pairs (dedupe near-identical ones from the two triangles
        // sharing an in-chart edge).
        let mut distinct: Vec<([f32; 2], [f32; 2])> = Vec::new();
        for &p in pairs {
            if !distinct
                .iter()
                .any(|q| uv_close(q.0, p.0) && uv_close(q.1, p.1))
            {
                distinct.push(p);
            }
        }
        if distinct.len() < 2 {
            continue;
        }
        // Pair the first two sides (a manifold seam has exactly two).
        let (a, b) = (distinct[0], distinct[1]);
        // Sample along the edge; count scales with the longer side's texel span.
        let len_a = uv_texel_len(a.0, a.1, width, height);
        let len_b = uv_texel_len(b.0, b.1, width, height);
        let k = (len_a.max(len_b).ceil() as i32).clamp(2, 64);
        for s in 0..k {
            let t = (s as f32 + 0.5) / k as f32;
            let pa = lerp_uv(a.0, a.1, t);
            let pb = lerp_uv(b.0, b.1, t);
            let ta = bilinear_tap(pa, width, height, w, h, &covered);
            let tb = bilinear_tap(pb, width, height, w, h, &covered);
            let (Some(ta), Some(tb)) = (ta, tb) else {
                continue;
            };
            // Row = sqrt(sw) * (side_a - side_b).
            let mut entries: Vec<(usize, f32)> = Vec::with_capacity(ta.len() + tb.len());
            let s = sw.sqrt();
            for (idx, wgt) in ta {
                entries.push((idx, s * wgt));
            }
            for (idx, wgt) in tb {
                entries.push((idx, -s * wgt));
            }
            rows.push(SeamRow { entries });
        }
    }
    if rows.is_empty() {
        return (radiance.to_vec(), stats);
    }

    // 3. Variables are the covered texels. Map texel index -> variable index.
    let mut var_of = vec![u32::MAX; n];
    let mut texel_of: Vec<usize> = Vec::new();
    for i in 0..n {
        if covered(i) {
            var_of[i] = texel_of.len() as u32;
            texel_of.push(i);
        }
    }
    let nv = texel_of.len();
    // Re-index rows into variable space.
    let rows: Vec<Vec<(usize, f32)>> = rows
        .into_iter()
        .map(|r| {
            r.entries
                .into_iter()
                .filter_map(|(idx, c)| {
                    let v = var_of[idx];
                    (v != u32::MAX).then_some((v as usize, c))
                })
                .collect()
        })
        .filter(|r: &Vec<(usize, f32)>| !r.is_empty())
        .collect();

    // Covered 4-neighbours per variable, for the correction-smoothness term. Two
    // texels are neighbours only if both are covered and adjacent in the atlas
    // (so smoothing never crosses the gutter into another chart).
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (v, &i) in texel_of.iter().enumerate() {
        let x = (i as i32) % w;
        let y = (i as i32) / w;
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let (sx, sy) = (x + dx, y + dy);
            if sx < 0 || sy < 0 || sx >= w || sy >= h {
                continue;
            }
            let ni = (sy * w + sx) as usize;
            let nv_ = var_of[ni];
            if nv_ != u32::MAX {
                neighbours[v].push(nv_ as usize);
            }
        }
    }

    stats.variables = nv;
    stats.seam_rows = rows.len();

    let lambda = params.data_weight.max(1e-4);
    let mu = params.smoothness.max(0.0);

    // Diagonal of M = R^T R + mu L + lambda I, for Jacobi preconditioning. The
    // smoothness term couples the whole chart, so plain CG spreads a correction
    // only ~one texel per iteration and needs O(chart width) iterations to
    // converge; the diagonal preconditioner cuts that sharply, which is what
    // drives the residual seam below visible at a fixed iteration budget.
    let mut diag = vec![lambda; nv];
    for i in 0..nv {
        diag[i] += mu * neighbours[i].len() as f32;
    }
    for row in &rows {
        for &(vi, c) in row {
            diag[vi] += c * c;
        }
    }

    // 4. Solve (R^T R + mu L + lambda I) x = mu L o + lambda o per channel with
    //    preconditioned conjugate gradient, matrix-free. R makes the two sides of
    //    each seam agree; the graph Laplacian L spreads that correction smoothly
    //    across the chart (so no gradient is left at the edge); lambda keeps the
    //    far interior anchored to the baked value o.
    let mut out = radiance.to_vec();
    for ch in 0..3 {
        let o: Vec<f32> = texel_of.iter().map(|&i| radiance[i][ch]).collect();
        let lo = laplacian(&neighbours, &o);
        let b: Vec<f32> = (0..nv).map(|i| mu * lo[i] + lambda * o[i]).collect();
        let (x, iters, residual) = conjugate_gradient(
            &rows,
            &neighbours,
            &diag,
            lambda,
            mu,
            &b,
            &o,
            params.iterations as usize,
            nv,
        );
        stats.iterations[ch] = iters;
        stats.residual[ch] = residual;
        for (v, &i) in texel_of.iter().enumerate() {
            out[i][ch] = x[v];
        }
    }
    (out, stats)
}

/// Graph Laplacian: `(L v)_i = sum_{j ~ i} (v_i - v_j)` over covered neighbours.
fn laplacian(neighbours: &[Vec<usize>], v: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; v.len()];
    for (i, ns) in neighbours.iter().enumerate() {
        let mut acc = 0.0f32;
        for &j in ns {
            acc += v[i] - v[j];
        }
        out[i] = acc;
    }
    out
}

/// Solve `(R^T R + mu L + lambda I) x = b` with Jacobi-preconditioned conjugate
/// gradient, applying the operator matrix-free. `diag` is the operator diagonal
/// (the preconditioner); `x0` seeds the iterate. Returns the solution, the
/// iterations run, and the final residual norm relative to the starting one.
#[allow(clippy::too_many_arguments)]
fn conjugate_gradient(
    rows: &[Vec<(usize, f32)>],
    neighbours: &[Vec<usize>],
    diag: &[f32],
    lambda: f32,
    mu: f32,
    b: &[f32],
    x0: &[f32],
    iters: usize,
    nv: usize,
) -> (Vec<f32>, u32, f32) {
    // M v = R^T (R v) + mu L v + lambda v
    let apply = |v: &[f32]| -> Vec<f32> {
        let mut rv = vec![0.0f32; rows.len()];
        for (k, row) in rows.iter().enumerate() {
            let mut d = 0.0f32;
            for &(vi, c) in row {
                d += c * v[vi];
            }
            rv[k] = d;
        }
        let mut out = vec![0.0f32; nv];
        for (k, row) in rows.iter().enumerate() {
            let y = rv[k];
            for &(vi, c) in row {
                out[vi] += c * y;
            }
        }
        let lv = laplacian(neighbours, v);
        for i in 0..nv {
            out[i] += mu * lv[i] + lambda * v[i];
        }
        out
    };
    // Jacobi preconditioner: z = r / diag.
    let precond = |r: &[f32]| -> Vec<f32> {
        (0..nv)
            .map(|i| {
                if diag[i] > 1e-20 {
                    r[i] / diag[i]
                } else {
                    r[i]
                }
            })
            .collect()
    };

    let mut x = x0.to_vec();
    let ax = apply(&x);
    let mut r: Vec<f32> = (0..nv).map(|i| b[i] - ax[i]).collect();
    let mut z = precond(&r);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let rr0 = dot(&r, &r);
    if rr0 <= 1e-20 {
        return (x, 0, 0.0);
    }
    let mut rr = rr0;
    let mut done = 0u32;
    for _ in 0..iters {
        let ap = apply(&p);
        let denom = dot(&p, &ap);
        if denom.abs() <= 1e-20 {
            break;
        }
        done += 1;
        let alpha = rz / denom;
        for i in 0..nv {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        rr = dot(&r, &r);
        if rr <= 1e-14 {
            break;
        }
        z = precond(&r);
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        for i in 0..nv {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    (x, done, (rr / rr0).sqrt())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Assign a canonical id per output vertex by welding coincident positions.
/// Vertices whose object-space positions round to the same grid cell (a fraction
/// of the bounding-box diagonal) share an id, so a chart cut and a periodic wrap
/// both become the same welded edge.
fn position_keys(positions: &[[f32; 3]]) -> Vec<u64> {
    use std::collections::HashMap;
    if positions.is_empty() {
        return Vec::new();
    }
    let mut lo = positions[0];
    let mut hi = positions[0];
    for p in positions {
        for c in 0..3 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
    let diag = {
        let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    };
    let eps = (diag * 1e-5).max(1e-8);
    let q = |v: f32| (v / eps).round() as i64;
    let mut ids: HashMap<(i64, i64, i64), u64> = HashMap::new();
    let mut out = Vec::with_capacity(positions.len());
    for p in positions {
        let key = (q(p[0]), q(p[1]), q(p[2]));
        let next = ids.len() as u64;
        out.push(*ids.entry(key).or_insert(next));
    }
    out
}

/// Bilinear tap of a UV point (in `[0, 1]`) against the atlas, keeping only
/// covered texels and renormalising their weights to sum to 1. Returns `None`
/// when no covered texel is touched.
fn bilinear_tap(
    uv: [f32; 2],
    width: u32,
    height: u32,
    w: i32,
    h: i32,
    covered: &impl Fn(usize) -> bool,
) -> Option<Tap> {
    // Texel centres sit at integer+0.5, matching GPU bilinear on the atlas.
    let fx = uv[0] * width as f32 - 0.5;
    let fy = uv[1] * height as f32 - 0.5;
    let i0 = fx.floor() as i32;
    let j0 = fy.floor() as i32;
    let tx = fx - i0 as f32;
    let ty = fy - j0 as f32;
    let corners = [
        (i0, j0, (1.0 - tx) * (1.0 - ty)),
        (i0 + 1, j0, tx * (1.0 - ty)),
        (i0, j0 + 1, (1.0 - tx) * ty),
        (i0 + 1, j0 + 1, tx * ty),
    ];
    let mut taps: Tap = Vec::with_capacity(4);
    let mut wsum = 0.0f32;
    for (i, j, wt) in corners {
        if wt <= 0.0 || i < 0 || j < 0 || i >= w || j >= h {
            continue;
        }
        let idx = (j * w + i) as usize;
        if !covered(idx) {
            continue;
        }
        taps.push((idx, wt));
        wsum += wt;
    }
    if taps.is_empty() || wsum <= 1e-6 {
        return None;
    }
    for t in &mut taps {
        t.1 /= wsum;
    }
    Some(taps)
}

fn uv_close(a: [f32; 2], b: [f32; 2]) -> bool {
    (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6
}

fn uv_texel_len(a: [f32; 2], b: [f32; 2], width: u32, height: u32) -> f32 {
    let dx = (a[0] - b[0]) * width as f32;
    let dy = (a[1] - b[1]) * height as f32;
    (dx * dx + dy * dy).sqrt()
}

fn lerp_uv(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}
