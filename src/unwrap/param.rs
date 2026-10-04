//! Flattening charts into the plane.
//!
//! A chart is first projected onto the plane of its area-weighted normal,
//! which segmentation guarantees does not fold. If the projection stretches
//! the surface too much it is replaced by a least-squares conformal map, kept
//! only if it neither folds nor crosses its own boundary; otherwise the
//! projection stands. A chart that cannot be flattened either way is split in
//! two and each half tried again. Every chart is finally scaled so its flat
//! area equals its surface area, turned into its smallest bounding box and
//! moved to the origin.

use super::mesh::{FaceSets, Topology, area_normal, chart_folds, dot, plane_basis};
use std::collections::HashMap;

/// The projection is kept when its area-weighted RMS stretch and its largest
/// stretch, both relative to the chart's mean scale, are within these.
const MAX_MEAN_STRETCH: f64 = 1.1;
const MAX_STRETCH: f64 = 1.25;
/// The conformal solve stops when the gradient has fallen by this factor.
const SOLVE_TOLERANCE: f64 = 1e-8;

/// One chart: a set of faces flattened together.
pub(super) struct Chart {
    /// Input faces in the chart.
    pub faces: Vec<u32>,
    /// Welded vertex per local vertex.
    pub verts: Vec<u32>,
    /// Local vertex per corner, three per entry of `faces`.
    pub corners: Vec<u32>,
    /// Flattened position per local vertex, in world units, with the bounding
    /// box's minimum at the origin.
    pub uv: Vec<[f32; 2]>,
    /// Bounding box size in world units.
    pub extent: [f32; 2],
}

impl Chart {
    /// A chart over `faces` with local vertices numbered in order of first use
    /// and no coordinates yet.
    pub fn new(faces: Vec<u32>, topo: &Topology, indices: &[u32]) -> Chart {
        let mut verts = Vec::new();
        let mut corners = Vec::with_capacity(faces.len() * 3);
        let mut local = std::collections::HashMap::with_capacity(faces.len() * 2);
        for &f in &faces {
            for c in 0..3 {
                let w = topo.weld[indices[f as usize * 3 + c] as usize];
                let id = *local.entry(w).or_insert_with(|| {
                    verts.push(w);
                    verts.len() as u32 - 1
                });
                corners.push(id);
            }
        }
        let n = verts.len();
        Chart {
            faces,
            verts,
            corners,
            uv: vec![[0.0; 2]; n],
            extent: [0.0; 2],
        }
    }
}

/// How the charts of one unwrap were flattened.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Stats {
    /// Kept the projection on its own merits.
    pub projected: u32,
    /// Flattened conformally.
    pub conformal: u32,
    /// The conformal map was invalid, so the stretched projection was kept.
    pub fallback: u32,
    /// Charts split because neither flattening was valid.
    pub splits: u32,
}

/// Flatten the chart over `faces` into `out`, splitting it if it cannot be
/// flattened whole.
pub(super) fn flatten(
    faces: Vec<u32>,
    positions: &[[f32; 3]],
    indices: &[u32],
    topo: &Topology,
    sets: &mut FaceSets,
    out: &mut Vec<Chart>,
    stats: &mut Stats,
) {
    let mut chart = Chart::new(faces, topo, indices);
    project(&mut chart, positions, topo);
    let q = quality(&chart, positions);
    let projected_valid = q.valid() && !boundary_crosses(&chart, topo, indices, sets);
    if projected_valid && q.mean <= MAX_MEAN_STRETCH && q.max <= MAX_STRETCH {
        stats.projected += 1;
        out.push(finish(chart, topo));
        return;
    }
    let projection = chart.uv.clone();
    if let Some(uv) = conformal(&chart, positions) {
        chart.uv = uv;
        if quality(&chart, positions).valid() && !boundary_crosses(&chart, topo, indices, sets) {
            stats.conformal += 1;
            out.push(finish(chart, topo));
            return;
        }
    }
    if projected_valid || chart.faces.len() == 1 {
        chart.uv = projection;
        stats.fallback += 1;
        out.push(finish(chart, topo));
        return;
    }
    stats.splits += 1;
    let (a, b) = sets.bisect(topo, &chart.faces);
    flatten(a, positions, indices, topo, sets, out, stats);
    flatten(b, positions, indices, topo, sets, out, stats);
}

/// Project `chart` onto the plane of its area-weighted normal.
fn project(chart: &mut Chart, positions: &[[f32; 3]], topo: &Topology) {
    let (t, b) = plane_basis(area_normal(topo, &chart.faces));
    for (uv, &w) in chart.uv.iter_mut().zip(&chart.verts) {
        let p = positions[w as usize];
        *uv = [dot(p, t), dot(p, b)];
    }
}

/// Scale `chart` so its flat area matches its surface area, then fit it in its
/// smallest bounding box at the origin.
fn finish(mut chart: Chart, topo: &Topology) -> Chart {
    let surface: f64 = chart
        .faces
        .iter()
        .map(|&f| topo.face_area[f as usize] as f64)
        .sum();
    let flat: f64 = (0..chart.faces.len())
        .map(|k| flat_area(&chart, k).abs())
        .sum();
    if flat > 0.0 {
        let s = (surface / flat).sqrt() as f32;
        for p in &mut chart.uv {
            *p = [p[0] * s, p[1] * s];
        }
    }
    chart.extent = fit_box(&mut chart.uv);
    chart
}

fn flat_area(chart: &Chart, k: usize) -> f64 {
    let c = &chart.corners[k * 3..k * 3 + 3];
    let (a, b, d) = (
        chart.uv[c[0] as usize],
        chart.uv[c[1] as usize],
        chart.uv[c[2] as usize],
    );
    0.5 * ((b[0] - a[0]) as f64 * (d[1] - a[1]) as f64
        - (d[0] - a[0]) as f64 * (b[1] - a[1]) as f64)
}

struct Quality {
    /// Area-weighted RMS stretch, relative to the chart's mean scale.
    mean: f64,
    /// Largest stretch of any face, relative to the chart's mean scale.
    max: f64,
    flipped: u32,
    zero: u32,
}

impl Quality {
    fn valid(&self) -> bool {
        self.flipped == 0 && self.zero == 0
    }
}

/// Stretch of the map from the flat chart back onto the surface, and the
/// faces that flipped or flattened to nothing.
fn quality(chart: &Chart, positions: &[[f32; 3]]) -> Quality {
    let (mut stretch, mut max, mut surface_total, mut flat_total) = (0.0f64, 0.0f64, 0.0, 0.0);
    let (mut flipped, mut zero) = (0, 0);
    for k in 0..chart.faces.len() {
        let c = &chart.corners[k * 3..k * 3 + 3];
        let p: Vec<[f64; 3]> = c
            .iter()
            .map(|&v| positions[chart.verts[v as usize] as usize].map(|x| x as f64))
            .collect();
        let t: Vec<[f64; 2]> = c
            .iter()
            .map(|&v| chart.uv[v as usize].map(|x| x as f64))
            .collect();
        let surface = 0.5 * len64(cross64(sub64(p[1], p[0]), sub64(p[2], p[0])));
        let flat = flat_area(chart, k);
        if flat.abs() <= surface * 1e-8 {
            zero += 1;
            continue;
        }
        if flat < 0.0 {
            flipped += 1;
        }
        let flat = flat.abs();
        // Derivatives of surface position along the two flat axes.
        let mut ss = [0.0; 3];
        let mut st = [0.0; 3];
        for i in 0..3 {
            ss[i] = (p[0][i] * (t[1][1] - t[2][1])
                + p[1][i] * (t[2][1] - t[0][1])
                + p[2][i] * (t[0][1] - t[1][1]))
                / (2.0 * flat);
            st[i] = (p[0][i] * (t[2][0] - t[1][0])
                + p[1][i] * (t[0][0] - t[2][0])
                + p[2][i] * (t[1][0] - t[0][0]))
                / (2.0 * flat);
        }
        let (a, b, d) = (dot64(ss, ss), dot64(ss, st), dot64(st, st));
        let big = (0.5 * (a + d + ((a - d) * (a - d) + 4.0 * b * b).sqrt())).sqrt();
        stretch += 0.5 * (a + d) * surface;
        max = max.max(big);
        surface_total += surface;
        flat_total += flat;
    }
    let norm = if surface_total > 0.0 {
        (flat_total / surface_total).sqrt()
    } else {
        1.0
    };
    Quality {
        mean: if surface_total > 0.0 {
            (stretch / surface_total).sqrt() * norm
        } else {
            1.0
        },
        max: max * norm,
        flipped,
        zero,
    }
}

/// Whether the chart's flattened boundary crosses itself.
fn boundary_crosses(chart: &Chart, topo: &Topology, indices: &[u32], sets: &mut FaceSets) -> bool {
    let slot: HashMap<u32, usize> = chart
        .faces
        .iter()
        .enumerate()
        .map(|(k, &f)| (f, k))
        .collect();
    let segments = sets.boundary(topo, indices, &chart.faces, |he| {
        let local = chart.corners[slot[&((he / 3) as u32)] * 3 + he % 3];
        chart.uv[local as usize].map(|x| x as f64)
    });
    let tris: Vec<[(u32, [f64; 2]); 3]> = chart
        .corners
        .chunks_exact(3)
        .map(|c| {
            [0, 1, 2].map(|k| {
                let v = c[k] as usize;
                (chart.verts[v], chart.uv[v].map(|x| x as f64))
            })
        })
        .collect();
    chart_folds(&segments, &tris)
}

/// Least-squares conformal map of `chart`, starting from its current
/// coordinates, with two far-apart boundary vertices held where they are.
/// `None` if the chart has no boundary or the solve fails.
fn conformal(chart: &Chart, positions: &[[f32; 3]]) -> Option<Vec<[f32; 2]>> {
    let n = chart.verts.len();
    let pos = |v: usize| positions[chart.verts[v] as usize].map(|x| x as f64);

    // Boundary vertices: ends of edges used by one face of the chart.
    let mut edges: HashMap<(u32, u32), u32> = HashMap::with_capacity(chart.corners.len());
    for tri in chart.corners.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    let mut on_boundary = vec![false; n];
    for (&(a, b), &count) in &edges {
        if count == 1 {
            on_boundary[a as usize] = true;
            on_boundary[b as usize] = true;
        }
    }
    let (pin_a, pin_b) = diameter(&on_boundary, pos)?;

    // Unknowns: u and v of every vertex but the two pinned ones.
    let mut column = vec![usize::MAX; 2 * n];
    let mut free = 0;
    for v in 0..n {
        if v != pin_a && v != pin_b {
            column[2 * v] = free;
            column[2 * v + 1] = free + 1;
            free += 2;
        }
    }
    let mut x0 = vec![0.0f64; free];
    for v in 0..n {
        if column[2 * v] != usize::MAX {
            x0[column[2 * v]] = chart.uv[v][0] as f64;
            x0[column[2 * v + 1]] = chart.uv[v][1] as f64;
        }
    }

    // Two rows per face: the real and imaginary parts of the conformality
    // condition in the face's own plane, weighted by its area.
    let mut rows: Vec<Row> = Vec::with_capacity(chart.faces.len() * 2);
    let mut rhs: Vec<f64> = Vec::with_capacity(chart.faces.len() * 2);
    for tri in chart.corners.chunks_exact(3) {
        let v = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let (p0, p1, p2) = (pos(v[0]), pos(v[1]), pos(v[2]));
        let e1 = sub64(p1, p0);
        let e2 = sub64(p2, p0);
        let l1 = len64(e1);
        let normal = cross64(e1, e2);
        let nl = len64(normal);
        if l1 <= 0.0 || nl <= 0.0 {
            continue;
        }
        let x = e1.map(|c| c / l1);
        let y = cross64(normal, x).map(|c| c / nl);
        let w = [[0.0, 0.0], [l1, 0.0], [dot64(e2, x), dot64(e2, y)]];
        let weight = 1.0 / nl.sqrt();
        let coef = [
            [(w[2][0] - w[1][0]) * weight, (w[2][1] - w[1][1]) * weight],
            [(w[0][0] - w[2][0]) * weight, (w[0][1] - w[2][1]) * weight],
            [(w[1][0] - w[0][0]) * weight, (w[1][1] - w[0][1]) * weight],
        ];
        for part in 0..2 {
            let mut row = Row::default();
            let mut b = 0.0;
            for j in 0..3 {
                let (re, im) = (coef[j][0], coef[j][1]);
                let (cu, cv) = if part == 0 { (re, -im) } else { (im, re) };
                for (k, c) in [(2 * v[j], cu), (2 * v[j] + 1, cv)] {
                    if column[k] == usize::MAX {
                        let pinned = chart.uv[k / 2][k % 2] as f64;
                        b -= c * pinned;
                    } else {
                        row.push(column[k] as u32, c);
                    }
                }
            }
            rows.push(row);
            rhs.push(b);
        }
    }
    let x = least_squares(&rows, &rhs, x0)?;
    let mut uv = chart.uv.clone();
    for v in 0..n {
        if column[2 * v] != usize::MAX {
            uv[v] = [x[column[2 * v]] as f32, x[column[2 * v + 1]] as f32];
        }
    }
    uv.iter()
        .all(|p| p[0].is_finite() && p[1].is_finite())
        .then_some(uv)
}

/// Two boundary vertices far apart: the extremes along whichever axis the
/// boundary spans furthest.
fn diameter(on_boundary: &[bool], pos: impl Fn(usize) -> [f64; 3]) -> Option<(usize, usize)> {
    let first = on_boundary.iter().position(|&b| b)?;
    let mut lo = [first; 3];
    let mut hi = [first; 3];
    for v in 0..on_boundary.len() {
        if !on_boundary[v] {
            continue;
        }
        let p = pos(v);
        for c in 0..3 {
            if p[c] < pos(lo[c])[c] {
                lo[c] = v;
            }
            if p[c] > pos(hi[c])[c] {
                hi[c] = v;
            }
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| {
            let la = len64(sub64(pos(hi[a]), pos(lo[a])));
            let lb = len64(sub64(pos(hi[b]), pos(lo[b])));
            la.total_cmp(&lb).then(b.cmp(&a))
        })
        .unwrap();
    (lo[axis] != hi[axis]).then_some((lo[axis], hi[axis]))
}

/// A sparse row of at most six entries.
#[derive(Default)]
struct Row {
    cols: [u32; 6],
    vals: [f64; 6],
    len: u8,
}

impl Row {
    fn push(&mut self, col: u32, val: f64) {
        self.cols[self.len as usize] = col;
        self.vals[self.len as usize] = val;
        self.len += 1;
    }

    fn entries(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        (0..self.len as usize).map(|k| (self.cols[k] as usize, self.vals[k]))
    }
}

/// Minimise `|A x - b|` by conjugate gradients on the normal equations, with
/// every column scaled to unit length, starting from `x`.
fn least_squares(rows: &[Row], b: &[f64], mut x: Vec<f64>) -> Option<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Some(x);
    }
    let mut scale = vec![0.0f64; n];
    for row in rows {
        for (c, v) in row.entries() {
            scale[c] += v * v;
        }
    }
    for s in &mut scale {
        *s = if *s > 0.0 { 1.0 / s.sqrt() } else { 0.0 };
    }
    // Work in scaled unknowns y = x / scale.
    let apply = |p: &[f64], out: &mut [f64]| {
        for (r, row) in rows.iter().enumerate() {
            out[r] = row.entries().map(|(c, v)| v * scale[c] * p[c]).sum();
        }
    };
    let apply_t = |r: &[f64], out: &mut [f64]| {
        out.iter_mut().for_each(|o| *o = 0.0);
        for (k, row) in rows.iter().enumerate() {
            for (c, v) in row.entries() {
                out[c] += v * scale[c] * r[k];
            }
        }
    };
    let mut y: Vec<f64> = x
        .iter()
        .zip(&scale)
        .map(|(xi, s)| if *s > 0.0 { xi / s } else { 0.0 })
        .collect();
    let mut q = vec![0.0; rows.len()];
    apply(&y, &mut q);
    let mut r: Vec<f64> = b.iter().zip(&q).map(|(bi, qi)| bi - qi).collect();
    let mut s = vec![0.0; n];
    apply_t(&r, &mut s);
    let mut p = s.clone();
    let mut gamma: f64 = s.iter().map(|v| v * v).sum();
    let start = gamma.sqrt();
    if start == 0.0 {
        return Some(x);
    }
    let limit = 4 * n + 100;
    for _ in 0..limit {
        apply(&p, &mut q);
        let qq: f64 = q.iter().map(|v| v * v).sum();
        if qq <= 0.0 {
            break;
        }
        let alpha = gamma / qq;
        for i in 0..n {
            y[i] += alpha * p[i];
        }
        for k in 0..rows.len() {
            r[k] -= alpha * q[k];
        }
        apply_t(&r, &mut s);
        let next: f64 = s.iter().map(|v| v * v).sum();
        if next.sqrt() <= SOLVE_TOLERANCE * start {
            break;
        }
        let beta = next / gamma;
        gamma = next;
        for i in 0..n {
            p[i] = s[i] + beta * p[i];
        }
    }
    for i in 0..n {
        x[i] = y[i] * scale[i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

fn sub64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len64(a: [f64; 3]) -> f64 {
    dot64(a, a).sqrt()
}

/// Turn `uv` to the orientation with the smallest bounding-box area (one of
/// the convex hull's edges lies along an axis of that box), move its minimum
/// to the origin, and return the box size.
fn fit_box(uv: &mut [[f32; 2]]) -> [f32; 2] {
    let hull = convex_hull(uv);
    let mut best = (f32::MAX, [1.0f32, 0.0]);
    for k in 0..hull.len() {
        let (a, b) = (hull[k], hull[(k + 1) % hull.len()]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
        if l <= 0.0 {
            continue;
        }
        let axis = [d[0] / l, d[1] / l];
        let (lo, hi) = bounds(&hull, axis);
        let area = (hi[0] - lo[0]) * (hi[1] - lo[1]);
        if area < best.0 {
            best = (area, axis);
        }
    }
    let axis = best.1;
    for p in uv.iter_mut() {
        *p = rotate(*p, axis);
    }
    let (lo, hi) = bounds(uv, [1.0, 0.0]);
    for p in uv.iter_mut() {
        *p = [p[0] - lo[0], p[1] - lo[1]];
    }
    [hi[0] - lo[0], hi[1] - lo[1]]
}

/// `p` in the frame whose x axis is `axis` (a unit vector).
fn rotate(p: [f32; 2], axis: [f32; 2]) -> [f32; 2] {
    [
        p[0] * axis[0] + p[1] * axis[1],
        -p[0] * axis[1] + p[1] * axis[0],
    ]
}

fn bounds(points: &[[f32; 2]], axis: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let mut lo = [f32::MAX; 2];
    let mut hi = [f32::MIN; 2];
    for &p in points {
        let q = rotate(p, axis);
        for c in 0..2 {
            lo[c] = lo[c].min(q[c]);
            hi[c] = hi[c].max(q[c]);
        }
    }
    (lo, hi)
}

/// Convex hull, counter-clockwise, by the monotone chain.
fn convex_hull(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut p: Vec<[f32; 2]> = points.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let turn = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut hull: Vec<[f32; 2]> = Vec::with_capacity(p.len() + 1);
    for pass in 0..2 {
        let start = hull.len();
        let iter: Box<dyn Iterator<Item = &[f32; 2]>> = if pass == 0 {
            Box::new(p.iter())
        } else {
            Box::new(p.iter().rev())
        };
        for &q in iter {
            while hull.len() >= start + 2
                && turn(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0.0
            {
                hull.pop();
            }
            hull.push(q);
        }
        hull.pop();
    }
    hull
}

#[cfg(test)]
mod tests {
    use super::super::mesh::{default_tolerance, topology};
    use super::*;

    /// A strip bent through `arc` radians around the y axis: developable, so a
    /// good flattening has no stretch at all.
    fn bent_strip(arc: f32) -> (Vec<[f32; 3]>, Vec<u32>) {
        let n = 24u32;
        let mut p = Vec::new();
        for k in 0..=n {
            let a = arc * (k as f32 / n as f32 - 0.5);
            for y in [0.0f32, 0.5, 1.0] {
                p.push([a.sin(), y, a.cos()]);
            }
        }
        let mut idx = Vec::new();
        for k in 0..n {
            for j in 0..2 {
                let a = k * 3 + j;
                idx.extend_from_slice(&[a, a + 3, a + 4, a, a + 4, a + 1]);
            }
        }
        (p, idx)
    }

    fn flatten_all(p: &[[f32; 3]], idx: &[u32]) -> (Vec<Chart>, Stats) {
        let topo = topology(p, None, idx, default_tolerance(p), None);
        let mut sets = FaceSets::new(idx.len() / 3);
        let mut out = Vec::new();
        let mut stats = Stats::default();
        let faces = (0..idx.len() as u32 / 3).collect();
        flatten(faces, p, idx, &topo, &mut sets, &mut out, &mut stats);
        (out, stats)
    }

    #[test]
    fn a_gentle_bend_keeps_its_projection() {
        let (p, idx) = bent_strip(0.3);
        let (charts, stats) = flatten_all(&p, &idx);
        assert_eq!((charts.len(), stats.projected), (1, 1));
    }

    #[test]
    fn a_strong_bend_is_flattened_conformally_without_stretch() {
        let (p, idx) = bent_strip(2.4);
        let (charts, stats) = flatten_all(&p, &idx);
        assert_eq!((charts.len(), stats.conformal), (1, 1), "{stats:?}");
        let q = quality(&charts[0], &p);
        assert!(q.valid());
        assert!(
            q.mean < 1.001 && q.max < 1.01,
            "stretch {} / {}",
            q.mean,
            q.max
        );
        // Unrolled, the strip is its arc length long and one unit wide.
        let e = charts[0].extent;
        let (long, short) = (e[0].max(e[1]), e[0].min(e[1]));
        let arc = 2.0 * 24.0 * (2.4f32 / 48.0).sin();
        assert!(
            (long - arc).abs() < 1e-3 && (short - 1.0).abs() < 1e-3,
            "{e:?}"
        );
    }

    #[test]
    fn fit_box_finds_a_turned_rectangle() {
        let a = 0.6f32;
        let (c, s) = (a.cos(), a.sin());
        let mut pts: Vec<[f32; 2]> = [[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [0.0, 1.0], [2.0, 0.5]]
            .iter()
            .map(|p| [p[0] * c - p[1] * s, p[0] * s + p[1] * c])
            .collect();
        let e = fit_box(&mut pts);
        let (w, h) = (e[0].max(e[1]), e[0].min(e[1]));
        assert!((w - 4.0).abs() < 1e-4 && (h - 1.0).abs() < 1e-4, "{e:?}");
        assert!(pts.iter().all(|p| p[0] >= -1e-5 && p[1] >= -1e-5));
    }

    #[test]
    fn hull_is_counter_clockwise() {
        let h = convex_hull(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]]);
        assert_eq!(h.len(), 4);
        let area: f32 = (0..4)
            .map(|k| {
                let (a, b) = (h[k], h[(k + 1) % 4]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum();
        assert!(area > 0.0);
    }
}
