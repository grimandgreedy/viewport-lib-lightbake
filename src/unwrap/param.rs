//! Flattening charts into the plane.

use super::mesh::{Topology, cross, dot, normalise};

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

/// Project `chart` onto the plane of its area-weighted normal, then turn and
/// move it so it sits in its smallest bounding box at the origin.
pub(super) fn project(chart: &mut Chart, positions: &[[f32; 3]], topo: &Topology) {
    let mut n = [0.0f32; 3];
    for &f in &chart.faces {
        let (fn_, a) = (topo.face_normal[f as usize], topo.face_area[f as usize]);
        for c in 0..3 {
            n[c] += fn_[c] * a;
        }
    }
    let (t, b) = basis(normalise(n));
    for (uv, &w) in chart.uv.iter_mut().zip(&chart.verts) {
        let p = positions[w as usize];
        *uv = [dot(p, t), dot(p, b)];
    }
    chart.extent = fit_box(&mut chart.uv);
}

/// Two unit vectors spanning the plane normal to `n`, with `t x b = n` so a
/// face wound counter-clockwise about `n` stays counter-clockwise in the plane.
fn basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let a = if n[0].abs() <= n[1].abs() && n[0].abs() <= n[2].abs() {
        [1.0, 0.0, 0.0]
    } else if n[1].abs() <= n[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let t = normalise(cross(a, n));
    let b = cross(n, t);
    (t, b)
}

/// Turn `uv` to the orientation with the smallest bounding-box area (one of
/// the convex hull's edges lies along an axis of that box), move its minimum
/// to the origin, and return the box size.
pub(super) fn fit_box(uv: &mut [[f32; 2]]) -> [f32; 2] {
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
    use super::*;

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
