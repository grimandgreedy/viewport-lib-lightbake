//! Welded topology: which input vertices share a position, and which faces meet
//! across each edge.

use std::collections::HashMap;

/// No half-edge: a boundary or non-manifold edge.
pub(super) const NONE: u32 = u32::MAX;

/// Connectivity of the input mesh, on welded vertices.
pub(super) struct Topology {
    /// Welded id per input vertex: the first input vertex within the weld
    /// tolerance of it.
    pub weld: Vec<u32>,
    /// Per half-edge (`3 * face + corner`, running from that corner to the
    /// next): the half-edge on the other side, or [`NONE`] where the edge is a
    /// boundary, is shared by more than two faces, or touches a degenerate face.
    pub opposite: Vec<u32>,
    /// Per half-edge: the input normals at either end differ across the edge.
    pub normal_seam: Vec<bool>,
    /// Unit normal per face (`+Z` for a degenerate face).
    pub face_normal: Vec<[f32; 3]>,
    /// World area per face.
    pub face_area: Vec<f32>,
    /// Faces with no area, or with two corners welded together. They take no
    /// part in charting.
    pub degenerate: Vec<bool>,
}

/// The default weld tolerance for a mesh: a millionth of its bounding-box
/// diagonal, so only vertices that are the same point up to rounding weld.
pub(super) fn default_tolerance(positions: &[[f32; 3]]) -> f32 {
    diagonal(positions) * 1e-6
}

fn diagonal(positions: &[[f32; 3]]) -> f32 {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for p in positions {
        for c in 0..3 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
    len(sub(hi, lo))
}

/// Weld id per vertex: the first vertex (in input order) within `tolerance` of
/// it, found through a hash grid with cells `tolerance` wide.
pub(super) fn weld(positions: &[[f32; 3]], tolerance: f32) -> Vec<u32> {
    let mut out = Vec::with_capacity(positions.len());
    if !(tolerance > 0.0) {
        let mut seen: HashMap<[u32; 3], u32> = HashMap::with_capacity(positions.len());
        for (i, p) in positions.iter().enumerate() {
            let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
            out.push(*seen.entry(key).or_insert(i as u32));
        }
        return out;
    }
    let inv = 1.0 / tolerance as f64;
    let cell = |p: [f32; 3]| {
        [
            (p[0] as f64 * inv).floor() as i64,
            (p[1] as f64 * inv).floor() as i64,
            (p[2] as f64 * inv).floor() as i64,
        ]
    };
    let tol2 = tolerance * tolerance;
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::with_capacity(positions.len());
    for (i, &p) in positions.iter().enumerate() {
        let c = cell(p);
        let mut found: Option<u32> = None;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let Some(reps) = grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) else {
                        continue;
                    };
                    for &r in reps {
                        let d = sub(positions[r as usize], p);
                        if dot(d, d) <= tol2 && found.is_none_or(|f| r < f) {
                            found = Some(r);
                        }
                    }
                }
            }
        }
        match found {
            Some(r) => out.push(r),
            None => {
                grid.entry(c).or_default().push(i as u32);
                out.push(i as u32);
            }
        }
    }
    out
}

/// Build the welded topology of a validated mesh.
pub(super) fn topology(
    positions: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    indices: &[u32],
    tolerance: f32,
) -> Topology {
    let weld = weld(positions, tolerance);
    let faces = indices.len() / 3;
    let diag = diagonal(positions);
    let tiny_area = diag * diag * 1e-14;

    let mut face_normal = Vec::with_capacity(faces);
    let mut face_area = Vec::with_capacity(faces);
    let mut degenerate = Vec::with_capacity(faces);
    for t in indices.chunks_exact(3) {
        let (a, b, c) = (
            positions[t[0] as usize],
            positions[t[1] as usize],
            positions[t[2] as usize],
        );
        let n = cross(sub(b, a), sub(c, a));
        let l = len(n);
        let area = 0.5 * l;
        let w = [
            weld[t[0] as usize],
            weld[t[1] as usize],
            weld[t[2] as usize],
        ];
        let degen = area <= tiny_area || w[0] == w[1] || w[1] == w[2] || w[0] == w[2];
        face_normal.push(if degen {
            [0.0, 0.0, 1.0]
        } else {
            [n[0] / l, n[1] / l, n[2] / l]
        });
        face_area.push(area);
        degenerate.push(degen);
    }

    // Pair up half-edges by their welded end points. An edge with exactly two
    // half-edges links them; any other count leaves it open.
    let mut edges: HashMap<(u32, u32), Vec<u32>> = HashMap::with_capacity(indices.len());
    for he in 0..indices.len() {
        if degenerate[he / 3] {
            continue;
        }
        let (a, b) = ends(&weld, indices, he);
        edges
            .entry((a.min(b), a.max(b)))
            .or_default()
            .push(he as u32);
    }
    let mut opposite = vec![NONE; indices.len()];
    let mut normal_seam = vec![false; indices.len()];
    for list in edges.values() {
        if let [h, o] = list[..] {
            opposite[h as usize] = o;
            opposite[o as usize] = h;
            if let Some(n) = normals {
                let seam = normals_differ(n, &weld, indices, h as usize, o as usize);
                normal_seam[h as usize] = seam;
                normal_seam[o as usize] = seam;
            }
        }
    }
    Topology {
        weld,
        opposite,
        normal_seam,
        face_normal,
        face_area,
        degenerate,
    }
}

/// Welded end points of half-edge `he`.
pub(super) fn ends(weld: &[u32], indices: &[u32], he: usize) -> (u32, u32) {
    let next = he - he % 3 + (he + 1) % 3;
    (weld[indices[he] as usize], weld[indices[next] as usize])
}

/// Whether two half-edges on the same welded edge carry different input
/// normals at either end point.
fn normals_differ(n: &[[f32; 3]], weld: &[u32], indices: &[u32], h: usize, o: usize) -> bool {
    let corner_at = |he: usize, w: u32| {
        let base = he - he % 3;
        (base..base + 3)
            .map(|k| indices[k] as usize)
            .find(|&v| weld[v] == w)
    };
    let (a, b) = ends(weld, indices, h);
    [a, b]
        .iter()
        .any(|&w| match (corner_at(h, w), corner_at(o, w)) {
            (Some(x), Some(y)) => x != y && dot(n[x], n[y]) < 0.999,
            _ => false,
        })
}

pub(super) fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(super) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

pub(super) fn normalise(a: [f32; 3]) -> [f32; 3] {
    let l = len(a);
    if l > 0.0 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Two unit vectors spanning the plane normal to `n`, with `t x b = n`, so a
/// face wound counter-clockwise about `n` stays counter-clockwise in the plane.
pub(super) fn plane_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let a = if n[0].abs() <= n[1].abs() && n[0].abs() <= n[2].abs() {
        [1.0, 0.0, 0.0]
    } else if n[1].abs() <= n[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let t = normalise(cross(a, n));
    (t, cross(n, t))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit cube with every face's corners split, as a mesh with flat normals
    /// is stored.
    fn split_cube() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
        let mut p = Vec::new();
        let mut n = Vec::new();
        let mut i = Vec::new();
        for axis in 0..3 {
            for sign in [-1.0f32, 1.0] {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let base = p.len() as u32;
                for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let mut q = [0.0f32; 3];
                    q[axis] = 0.5 * sign;
                    q[u] = 0.5 * a;
                    q[v] = 0.5 * b * sign;
                    p.push(q);
                    let mut m = [0.0f32; 3];
                    m[axis] = sign;
                    n.push(m);
                }
                i.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        (p, n, i)
    }

    #[test]
    fn split_cube_welds_to_a_closed_manifold() {
        let (p, n, i) = split_cube();
        let t = topology(&p, Some(&n), &i, default_tolerance(&p));
        let mut ids = t.weld.clone();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 8);
        assert!(
            t.opposite.iter().all(|&o| o != NONE),
            "every edge is shared"
        );
        for (h, &o) in t.opposite.iter().enumerate() {
            assert_eq!(t.opposite[o as usize] as usize, h);
        }
        // 18 welded edges: 12 cube edges (normal seams) and 6 face diagonals.
        let seams = t.normal_seam.iter().filter(|&&s| s).count();
        assert_eq!(seams, 24, "12 cube edges, two half-edges each");
    }

    #[test]
    fn near_points_weld_across_a_cell_boundary() {
        let tol = 1e-3;
        let p = [
            [0.0, 0.0, 0.0],
            [0.0009999, 0.0, 0.0],
            [0.0011, 0.0, 0.0],
            [5.0, 0.0, 0.0],
        ];
        // Welding is to the first vertex, not chained: the third point is within
        // the tolerance of the second but not of the first.
        assert_eq!(weld(&p, tol), vec![0, 0, 2, 3]);
        assert_eq!(weld(&p, 0.0), vec![0, 1, 2, 3]);
    }

    #[test]
    fn a_three_face_edge_is_open() {
        // Three triangles on the edge (0, 1).
        let p = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [-0.5, 0.8, 0.0],
            [-0.5, -0.8, 0.0],
        ];
        let i = [0, 2, 1, 0, 1, 3, 1, 0, 4];
        let t = topology(&p, None, &i, default_tolerance(&p));
        let open = t.opposite.iter().filter(|&&o| o == NONE).count();
        assert_eq!(open, 9, "the shared edge and all outer edges are open");
    }

    #[test]
    fn zero_area_faces_are_degenerate() {
        let p = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let i = [0, 1, 3, 0, 1, 2, 0, 0, 3];
        let t = topology(&p, None, &i, default_tolerance(&p));
        assert_eq!(t.degenerate, vec![false, true, true]);
        assert!(t.opposite[..3].iter().all(|&o| o == NONE));
    }
}
