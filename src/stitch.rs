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

/// The unwrap data [`stitch`] needs to locate seams. These are the unwrap
/// output arrays, index-parallel by output vertex for `positions`, `uv1` and
/// `normals`.
pub struct StitchGeometry<'a> {
    /// Object-space position per output vertex (the unwrap's `positions`). Seams
    /// are matched by position, not vertex id: two edges that coincide in space
    /// but differ in UV are the two sides of a seam. Matching on position catches
    /// both the unwrap's chart cuts and a mesh's own periodic wrap (where the closed
    /// surface meets at coincident but distinct vertices, e.g. a torus tube).
    pub positions: &'a [[f32; 3]],
    /// Lightmap UV per output vertex, normalised to `[0, 1]` (the unwrap's
    /// `uv1`).
    pub uv1: &'a [[f32; 2]],
    /// Triangle indices into the output vertex arrays (the unwrap's `indices`).
    pub indices: &'a [u32],
    /// Shading normal per output vertex (the unwrap's `normals`), if known. A
    /// seam whose two sides carry different normals at either end is a hard
    /// edge, where the lighting really does differ, and is left alone. A seam
    /// where the faces on its two sides meet at more than
    /// [`StitchParams::crease_angle`] is left alone too, normals or not.
    pub normals: Option<&'a [[f32; 3]]>,
}

/// Seam-stitch controls. [`StitchParams::default`] stitches firmly, spreads the
/// correction smoothly into each chart, and stays anchored to the baked values.
#[derive(Clone, Copy, Debug)]
pub struct StitchParams {
    /// Cap on conjugate-gradient iterations. The solve normally stops earlier,
    /// on `tolerance`; the default converges in about 100.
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
    /// Stop once each channel's residual norm has fallen to this fraction of its
    /// starting value. The default lands within a fraction of a percent of the
    /// fully converged result. 0 runs to `iterations` (or to an absolute floor
    /// near float precision).
    pub tolerance: f32,
    /// Seams whose two faces meet at more than this angle (radians) are
    /// treated as hard edges and not stitched, even where smooth shading
    /// normals run across them. The default is about 35 degrees.
    pub crease_angle: f32,
}

impl Default for StitchParams {
    fn default() -> Self {
        StitchParams {
            iterations: 400,
            data_weight: 0.01,
            smoothness: 1.0,
            seam_weight: 12.0,
            tolerance: 3e-5,
            crease_angle: 0.61,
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
    // Face normals must agree within the crease angle (and shading normals,
    // when given, to within rounding: see `Side::crease`).
    let same_face = params.crease_angle.cos();
    // key: (min vkey, max vkey) -> one side per triangle edge: UV and shading normal at
    // the min-key end, then at the max-key end.
    let mut edges: HashMap<(u64, u64), Vec<Side>> = HashMap::new();
    for tri in geom.indices.chunks_exact(3) {
        // A triangle whose corners share one UV point (the unwrap collapses
        // degenerate and left-out triangles that way) owns no texels, so its
        // edges are not a side of any seam.
        let uv = |k: usize| geom.uv1[tri[k] as usize];
        if uv_close(uv(0), uv(1)) && uv_close(uv(0), uv(2)) {
            continue;
        }
        let face = face_normal(geom.positions, tri);
        let shading = |v: usize| geom.normals.map(|n| unit(n[v]));
        for e in 0..3 {
            let ia = tri[e] as usize;
            let ib = tri[(e + 1) % 3] as usize;
            let (ka, kb) = (vkey[ia], vkey[ib]);
            if ka == kb {
                continue;
            }
            let (lo, hi, a, b) = if ka < kb {
                (ka, kb, ia, ib)
            } else {
                (kb, ka, ib, ia)
            };
            edges.entry((lo, hi)).or_default().push(Side {
                uv: (geom.uv1[a], geom.uv1[b]),
                face,
                shading: (shading(a), shading(b)),
            });
        }
    }

    // 2. Build seam constraint rows from edges that appear at two distinct UV
    //    locations (the two sides of a cut).
    let mut rows: Vec<SeamRow> = Vec::new();
    let sw = params.seam_weight.max(0.0); // per-sample seam weight
    // Visit edges in key order: hash-map order varies from run to run, and the
    // row order sets the order the seam terms are summed in.
    let mut edges: Vec<_> = edges.into_iter().collect();
    edges.sort_unstable_by_key(|(k, _)| *k);
    for (_, pairs) in &edges {
        // Distinct UV pairs (dedupe near-identical ones from the two triangles
        // sharing an in-chart edge).
        let mut distinct: Vec<&Side> = Vec::new();
        for p in pairs {
            if !distinct
                .iter()
                .any(|q| uv_close(q.uv.0, p.uv.0) && uv_close(q.uv.1, p.uv.1))
            {
                distinct.push(p);
            }
        }
        if distinct.len() < 2 {
            continue;
        }
        // Pair the first two sides (a manifold seam has exactly two). A hard
        // edge keeps its step: the two faces are lit differently.
        if distinct[0].crease(distinct[1], same_face) {
            continue;
        }
        let (a, b) = (distinct[0].uv, distinct[1].uv);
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

    let lambda = params.data_weight.max(1e-4);
    let mu = params.smoothness.max(0.0);

    // 3. Variables are the covered texels. Solve for the correction d = x - o
    //    rather than x: it is driven only by the seam mismatch, and starts at 0.
    let mut var_of = vec![u32::MAX; n];
    let mut texel_of: Vec<usize> = Vec::new();
    for i in 0..n {
        if covered(i) {
            var_of[i] = texel_of.len() as u32;
            texel_of.push(i);
        }
    }
    let nv = texel_of.len();

    // Seam rows in variable space, flattened (row k spans row_start[k]..[k+1]).
    let mut row_start = vec![0u32];
    let mut row_var: Vec<u32> = Vec::new();
    let mut row_coef: Vec<f32> = Vec::new();
    for row in &rows {
        let before = row_var.len();
        for &(idx, c) in &row.entries {
            let v = var_of[idx];
            if v != u32::MAX {
                row_var.push(v);
                row_coef.push(c);
            }
        }
        if row_var.len() > before {
            row_start.push(row_var.len() as u32);
        }
    }
    let nrows = row_start.len() - 1;

    // Covered 4-neighbours, for the smoothness term, flattened like the rows.
    // Two texels are neighbours only if both are covered and adjacent in the
    // atlas, so smoothing never crosses the gutter into another chart.
    let mut nb_start = Vec::with_capacity(nv + 1);
    nb_start.push(0u32);
    let mut nb: Vec<u32> = Vec::with_capacity(nv * 4);
    for &i in &texel_of {
        let (x, y) = ((i as i32) % w, (i as i32) / w);
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let (sx, sy) = (x + dx, y + dy);
            if sx < 0 || sy < 0 || sx >= w || sy >= h {
                continue;
            }
            let v = var_of[(sy * w + sx) as usize];
            if v != u32::MAX {
                nb.push(v);
            }
        }
        nb_start.push(nb.len() as u32);
    }

    stats.variables = nv;
    stats.seam_rows = nrows;

    // Inverse diagonal of M = R^T R + mu L + lambda I, the Jacobi
    // preconditioner. The smoothness term couples the whole chart, so plain CG
    // spreads a correction about one texel per iteration; scaling by the
    // diagonal cuts the iterations needed sharply.
    let mut inv_diag: Vec<f32> = nb_start
        .windows(2)
        .map(|w| lambda + mu * (w[1] - w[0]) as f32)
        .collect();
    for (&v, &c) in row_var.iter().zip(&row_coef) {
        inv_diag[v as usize] += c * c;
    }
    for d in &mut inv_diag {
        *d = if *d > 1e-20 { 1.0 / *d } else { 1.0 };
    }

    // 4. Solve (R^T R + mu L + lambda I) d = -R^T R o for all three channels at
    //    once with preconditioned conjugate gradient, matrix-free. R makes the
    //    two sides of each seam agree; the graph Laplacian L spreads that
    //    correction smoothly into the chart (so no step is left at the edge);
    //    lambda keeps the far interior anchored to the baked value o.
    let op = Operator {
        row_start: &row_start,
        row_var: &row_var,
        row_coef: &row_coef,
        nb_start: &nb_start,
        nb: &nb,
        lambda,
        mu,
    };
    let o: Vec<[f32; 3]> = texel_of
        .iter()
        .map(|&i| [radiance[i][0], radiance[i][1], radiance[i][2]])
        .collect();
    // b = -R^T R o.
    let mut b = vec![[0.0f32; 3]; nv];
    for k in 0..nrows {
        let span = row_start[k] as usize..row_start[k + 1] as usize;
        let mut ro = [0.0f32; 3];
        for e in span.clone() {
            let ov = o[row_var[e] as usize];
            for c in 0..3 {
                ro[c] += row_coef[e] * ov[c];
            }
        }
        for e in span {
            let bv = &mut b[row_var[e] as usize];
            for c in 0..3 {
                bv[c] -= row_coef[e] * ro[c];
            }
        }
    }
    let solve = conjugate_gradient(&op, &inv_diag, &b, params);
    stats.iterations = solve.iterations;
    stats.residual = solve.residual;

    let mut out = radiance.to_vec();
    for (v, &i) in texel_of.iter().enumerate() {
        for c in 0..3 {
            out[i][c] = o[v][c] + solve.d[v][c];
        }
    }
    (out, stats)
}

/// The stitch system `M = R^T R + mu L + lambda I` over the unknowns, applied
/// without forming it.
struct Operator<'a> {
    row_start: &'a [u32],
    row_var: &'a [u32],
    row_coef: &'a [f32],
    nb_start: &'a [u32],
    nb: &'a [u32],
    lambda: f32,
    mu: f32,
}

impl Operator<'_> {
    /// The local part of `M v` for unknowns `first..first + out.len()`:
    /// `lambda v + mu L v`, where `(L v)_i` sums `v_i - v_j` over neighbours.
    fn apply_local(&self, v: &[[f32; 3]], first: usize, out: &mut [[f32; 3]]) {
        for (k, o) in out.iter_mut().enumerate() {
            let i = first + k;
            let ns = &self.nb[self.nb_start[i] as usize..self.nb_start[i + 1] as usize];
            let mut sum = [0.0f32; 3];
            for &j in ns {
                let vj = v[j as usize];
                for c in 0..3 {
                    sum[c] += vj[c];
                }
            }
            let s = self.lambda + self.mu * ns.len() as f32;
            for c in 0..3 {
                o[c] = s * v[i][c] - self.mu * sum[c];
            }
        }
    }

    /// `rv = R v`, one entry per seam row.
    fn apply_rows(&self, v: &[[f32; 3]], rv: &mut [[f32; 3]]) {
        for (k, r) in rv.iter_mut().enumerate() {
            let mut d = [0.0f32; 3];
            for e in self.row_start[k] as usize..self.row_start[k + 1] as usize {
                let vv = v[self.row_var[e] as usize];
                for c in 0..3 {
                    d[c] += self.row_coef[e] * vv[c];
                }
            }
            *r = d;
        }
    }

    /// `out += R^T rv`.
    fn add_rows_transposed(&self, rv: &[[f32; 3]], out: &mut [[f32; 3]]) {
        for (k, r) in rv.iter().enumerate() {
            for e in self.row_start[k] as usize..self.row_start[k + 1] as usize {
                let o = &mut out[self.row_var[e] as usize];
                for c in 0..3 {
                    o[c] += self.row_coef[e] * r[c];
                }
            }
        }
    }
}

struct Solve {
    d: Vec<[f32; 3]>,
    iterations: [u32; 3],
    residual: [f32; 3],
}

/// Per-unknown CG state updated together each iteration.
#[derive(Clone, Copy, Default)]
struct State {
    d: [f32; 3],
    r: [f32; 3],
    z: [f32; 3],
}

/// Unknowns per parallel block.
const BLOCK: usize = 32768;

/// Solve `M d = b` from `d = 0` with Jacobi-preconditioned conjugate gradient,
/// all three channels in lockstep: one operator pass per iteration serves every
/// channel, and a channel stops updating once its residual norm has fallen to
/// `params.tolerance` of its starting value (or to an absolute floor). The
/// per-unknown work runs in parallel blocks; the seam rows are few and run on
/// one thread.
fn conjugate_gradient(
    op: &Operator,
    inv_diag: &[f32],
    b: &[[f32; 3]],
    params: &StitchParams,
) -> Solve {
    use crate::par::{for_blocks, map_blocks};
    let nv = b.len();
    let nrows = op.row_start.len() - 1;
    let mut st: Vec<State> = (0..nv)
        .map(|i| State {
            d: [0.0; 3],
            r: b[i],
            z: [
                b[i][0] * inv_diag[i],
                b[i][1] * inv_diag[i],
                b[i][2] * inv_diag[i],
            ],
        })
        .collect();
    let mut p: Vec<[f32; 3]> = st.iter().map(|s| s.z).collect();
    let mut ap = vec![[0.0f32; 3]; nv];
    let mut rv = vec![[0.0f32; 3]; nrows];

    let sum = |parts: Vec<[f64; 3]>| {
        let mut t = [0.0f64; 3];
        for q in parts {
            for c in 0..3 {
                t[c] += q[c];
            }
        }
        t
    };
    let rr0 = dot3(st.iter().map(|s| (s.r, s.r)));
    let mut rz = dot3(st.iter().map(|s| (s.r, s.z)));
    let tol2 = f64::from(params.tolerance.max(0.0)).powi(2);
    let mut active = [true; 3];
    let mut iterations = [0u32; 3];
    let mut rr = rr0;
    for c in 0..3 {
        if rr0[c] <= 1e-20 {
            active[c] = false;
        }
    }
    for _ in 0..params.iterations {
        if !active.iter().any(|&a| a) {
            break;
        }
        // ap = M p, and p.ap. The seam part of p.ap is |R p|^2.
        let p_ref = &p;
        let parts = map_blocks(&mut ap, BLOCK, |first, out| {
            op.apply_local(p_ref, first, out);
            dot3((0..out.len()).map(|k| (p_ref[first + k], out[k])))
        });
        let mut pap = sum(parts);
        op.apply_rows(&p, &mut rv);
        op.add_rows_transposed(&rv, &mut ap);
        let rp = dot3(rv.iter().map(|r| (*r, *r)));
        let mut alpha = [0.0f32; 3];
        for c in 0..3 {
            pap[c] += rp[c];
            if active[c] && pap[c].abs() <= 1e-20 {
                active[c] = false;
            }
            if active[c] {
                alpha[c] = (rz[c] / pap[c]) as f32;
                iterations[c] += 1;
            }
        }

        // d += alpha p, r -= alpha ap, z = r / diag; with r.r and r.z.
        let ap_ref = &ap;
        let parts = map_blocks(&mut st, BLOCK, |first, out| {
            let mut acc = [[0.0f64; 3]; 2];
            for (k, s) in out.iter_mut().enumerate() {
                let i = first + k;
                for c in 0..3 {
                    s.d[c] += alpha[c] * p_ref[i][c];
                    s.r[c] -= alpha[c] * ap_ref[i][c];
                    s.z[c] = s.r[c] * inv_diag[i];
                    acc[0][c] += f64::from(s.r[c]) * f64::from(s.r[c]);
                    acc[1][c] += f64::from(s.r[c]) * f64::from(s.z[c]);
                }
            }
            acc
        });
        let mut rz_new = [0.0f64; 3];
        rr = [0.0; 3];
        for q in parts {
            for c in 0..3 {
                rr[c] += q[0][c];
                rz_new[c] += q[1][c];
            }
        }
        let mut beta = [0.0f32; 3];
        for c in 0..3 {
            if active[c] && (rr[c] <= 1e-14 || rr[c] <= tol2 * rr0[c]) {
                active[c] = false;
            }
            if active[c] {
                beta[c] = (rz_new[c] / rz[c]) as f32;
            }
            rz[c] = rz_new[c];
        }

        // p = z + beta p.
        let st_ref = &st;
        for_blocks(&mut p, BLOCK, |first, out| {
            for (k, pv) in out.iter_mut().enumerate() {
                let z = st_ref[first + k].z;
                for c in 0..3 {
                    pv[c] = z[c] + beta[c] * pv[c];
                }
            }
        });
    }
    let mut residual = [0.0f32; 3];
    for c in 0..3 {
        if rr0[c] > 0.0 {
            residual[c] = (rr[c] / rr0[c]).sqrt() as f32;
        }
    }
    Solve {
        d: st.into_iter().map(|s| s.d).collect(),
        iterations,
        residual,
    }
}

/// Per-channel dot product of pairs, accumulated in f64.
fn dot3(pairs: impl Iterator<Item = ([f32; 3], [f32; 3])>) -> [f64; 3] {
    let mut s = [0.0f64; 3];
    for (x, y) in pairs {
        for c in 0..3 {
            s[c] += f64::from(x[c]) * f64::from(y[c]);
        }
    }
    s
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

/// One triangle's view of a welded edge: UV and shading normal at the
/// lower-key end, then at the higher-key end, and the triangle's face normal.
struct Side {
    uv: ([f32; 2], [f32; 2]),
    face: [f32; 3],
    shading: (Option<[f32; 3]>, Option<[f32; 3]>),
}

impl Side {
    /// Whether this side and `other` meet at a hard edge: the face normals'
    /// cosine is below `same_face`, or the shading normals differ at either end.
    fn crease(&self, other: &Side, same_face: f32) -> bool {
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        // A zero normal (a triangle with no area) says nothing either way.
        let differ = |a: [f32; 3], b: [f32; 3], same: f32| {
            dot(a, a) > 0.5 && dot(b, b) > 0.5 && dot(a, b) < same
        };
        let shading = |a: Option<[f32; 3]>, b: Option<[f32; 3]>| match (a, b) {
            (Some(a), Some(b)) => differ(a, b, 0.9995),
            _ => false,
        };
        differ(self.face, other.face, same_face)
            || shading(self.shading.0, other.shading.0)
            || shading(self.shading.1, other.shading.1)
    }
}

fn face_normal(positions: &[[f32; 3]], tri: &[u32]) -> [f32; 3] {
    let p = |k: usize| positions[tri[k] as usize];
    let (a, b, c) = (p(0), p(1), p(2));
    let (u, v) = (
        [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
        [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
    );
    unit([
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ])
}

fn unit(n: [f32; 3]) -> [f32; 3] {
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if l > 0.0 {
        [n[0] / l, n[1] / l, n[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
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
