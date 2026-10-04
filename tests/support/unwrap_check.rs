//! What every unwrap must satisfy, the meshes it is checked on, and the numbers
//! used to compare one unwrap against another.
//!
//! [`check`] takes an [`UnwrapResult`] and reports violations (anything that
//! would corrupt a bake: a lost or moved triangle, a UV outside the atlas,
//! overlapping texels, charts closer than the gutter, flipped triangles) and
//! [`Metrics`] (chart count, seam length, atlas fill, stretch). [`cases`] is the
//! mesh set: simple solids, curved surfaces, the hard cases for a planar
//! projection, and broken input. Include it next to `fixture.rs`, whose meshes
//! it reuses.

#![allow(dead_code)]

use crate::fixture::{self, Mesh};
use std::collections::{HashMap, VecDeque};
use viewport_lib_lightbake::{UnwrapInput, UnwrapOptions, UnwrapResult};

/// A mesh to unwrap.
pub struct Case {
    pub name: &'static str,
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub indices: Vec<u32>,
}

impl Case {
    pub fn input(&self) -> UnwrapInput<'_> {
        UnwrapInput {
            positions: &self.positions,
            normals: self.normals.as_deref(),
            indices: &self.indices,
        }
    }

    /// Total surface area in world units.
    pub fn area(&self) -> f32 {
        self.indices
            .chunks_exact(3)
            .map(|t| {
                tri_area3(
                    self.positions[t[0] as usize],
                    self.positions[t[1] as usize],
                    self.positions[t[2] as usize],
                )
            })
            .sum()
    }

    fn from_mesh(name: &'static str, m: Mesh) -> Case {
        Case {
            name,
            positions: m.positions,
            normals: Some(m.normals),
            indices: m.indices,
        }
    }

    fn bare(name: &'static str, positions: Vec<[f32; 3]>, indices: Vec<u32>) -> Case {
        Case {
            name,
            positions,
            normals: None,
            indices,
        }
    }
}

/// Every test mesh.
pub fn cases() -> Vec<Case> {
    let mut out = vec![
        Case::bare("quad", quad_positions(), vec![0, 1, 2, 0, 2, 3]),
        cube_shared(),
        Case::from_mesh("cube split", fixture::cuboid(1.0, 1.0, 1.0)),
        Case::from_mesh("uv sphere", uv_sphere(1.0, 32, 16)),
        Case::from_mesh("icosphere", fixture::icosphere(1.0, 3)),
        Case::from_mesh("torus 48", fixture::torus(1.0, 0.4, 48, 24)),
        Case::from_mesh("height field", height_field(32)),
        spiral_ramp(),
        l_prism(),
        Case::from_mesh("cylinder", cylinder(0.5, 2.0, 32)),
        degenerate(),
        non_manifold(),
        two_cubes(),
        thin_strip(),
    ];
    for o in fixture::scene_objects() {
        out.push(Case::from_mesh(o.name, o.mesh));
    }
    out.extend(complex_cases());
    out
}

/// Harder meshes than the primitives: irregular, wavy, knotted, holed,
/// non-orientable and faceted surfaces, generated from fixed seeds.
pub fn complex_cases() -> Vec<Case> {
    vec![
        Case::from_mesh("wavy sheet", wavy_sheet(64)),
        Case::from_mesh("blob", blob()),
        Case::from_mesh("bumpy torus", bumpy_torus(96, 32)),
        Case::from_mesh("trefoil knot", trefoil_knot(192, 16)),
        Case::from_mesh("rock", rock(7)),
        Case::from_mesh("terrain", jittered_terrain(48, 0.2, 3)),
        Case::from_mesh("folded terrain", jittered_terrain(48, 0.4, 3)),
        Case::from_mesh("holey sphere", holey_sphere(11)),
        mobius_strip(128, 4),
        gear(24),
        Case::from_mesh("twisted bar", twisted_bar(48)),
    ]
}

/// Option sets every case is checked under: the default sizing, the
/// showcase's fixed page with a wide gutter, and a fixed density on a page
/// small enough that charts spill onto more pages.
pub fn option_sets(case: &Case) -> Vec<(&'static str, UnwrapOptions)> {
    // About 1.5 pages of 256 x 256 worth of surface.
    let spill_tpu = (1.5 * 256.0 * 256.0 / case.area().max(1e-6)).sqrt();
    vec![
        (
            "res 512, pad 2",
            UnwrapOptions {
                resolution: 512,
                padding: 2,
                ..Default::default()
            },
        ),
        (
            "res 1024, pad 6",
            UnwrapOptions {
                resolution: 1024,
                padding: 6,
                ..Default::default()
            },
        ),
        (
            "spill 256, pad 2",
            UnwrapOptions {
                resolution: 256,
                texels_per_unit: spill_tpu,
                padding: 2,
                ..Default::default()
            },
        ),
    ]
}

/// Comparison numbers for one unwrap.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    /// Charts found in the output (triangles joined through shared points with
    /// equal UVs).
    pub charts: u32,
    pub pages: u32,
    pub width: u32,
    pub height: u32,
    /// World length of interior edges whose two sides do not share UVs.
    pub seam_length: f32,
    /// Texels touched by a chart over all texels on all pages.
    pub fill: f32,
    /// Area-weighted L2 stretch, 1 when every triangle has the same uniform
    /// texel density.
    pub stretch: f32,
    /// 95th over 5th percentile of per-triangle texel density (area weighted).
    pub density_spread: f32,
    /// Fewest empty texels between two charts on one page, capped at twice the gutter
    /// plus four. `u32::MAX` when no page holds two charts.
    pub min_gap: u32,
    /// +1 or -1 when every chart has the same UV winding, 0 when mixed.
    pub orientation: i32,
}

pub struct Report {
    pub metrics: Metrics,
    pub violations: Vec<String>,
}

impl Report {
    pub fn assert_valid(&self, what: &str) {
        assert!(
            self.violations.is_empty(),
            "{what}: {}",
            self.violations.join("; ")
        );
    }
}

/// Check `r` against the input it was made from.
pub fn check(case: &Case, opts: &UnwrapOptions, r: &UnwrapResult) -> Report {
    let mut v = Vec::new();
    let mut m = Metrics {
        pages: r.atlas_count,
        width: r.width,
        height: r.height,
        min_gap: u32::MAX,
        ..Default::default()
    };
    let n_out = r.positions.len();
    if [
        r.normals.len(),
        r.uv1.len(),
        r.atlas_index.len(),
        r.xref.len(),
    ]
    .iter()
    .any(|&l| l != n_out)
    {
        v.push("output vertex arrays differ in length".into());
        return Report {
            metrics: m,
            violations: v,
        };
    }
    if r.indices.len() != case.indices.len() {
        v.push(format!(
            "{} output indices for {} input indices",
            r.indices.len(),
            case.indices.len()
        ));
        return Report {
            metrics: m,
            violations: v,
        };
    }
    if r.indices.iter().any(|&i| i as usize >= n_out) {
        v.push("output index out of range".into());
        return Report {
            metrics: m,
            violations: v,
        };
    }

    // Output triangle i is input triangle i, corner for corner.
    let mut moved = 0;
    for (k, (&o, &i)) in r.indices.iter().zip(&case.indices).enumerate() {
        let src = r.xref[o as usize] as usize;
        if src >= case.positions.len() || r.positions[o as usize] != case.positions[src] {
            v.push(format!("output vertex {o} does not match its xref"));
            break;
        }
        if r.positions[o as usize] != case.positions[i as usize] && moved == 0 {
            moved = k / 3 + 1;
        }
    }
    if moved > 0 {
        v.push(format!(
            "triangle order not kept (first moved: {})",
            moved - 1
        ));
    }

    let mut bad_uv = 0;
    for (k, uv) in r.uv1.iter().enumerate() {
        let page = r.atlas_index[k];
        if page == u32::MAX {
            continue;
        }
        if page >= r.atlas_count {
            v.push(format!("vertex {k} on page {page} of {}", r.atlas_count));
            break;
        }
        let tol = 1e-5;
        if !(uv[0].is_finite() && uv[1].is_finite())
            || uv[0] < -tol
            || uv[1] < -tol
            || uv[0] > 1.0 + tol
            || uv[1] > 1.0 + tol
        {
            bad_uv += 1;
        }
    }
    if bad_uv > 0 {
        v.push(format!("{bad_uv} UVs outside [0, 1]"));
    }
    let tris: Vec<[usize; 3]> = r
        .indices
        .chunks_exact(3)
        .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
        .collect();
    let split_page = tris.iter().any(|t| {
        r.atlas_index[t[0]] != r.atlas_index[t[1]] || r.atlas_index[t[0]] != r.atlas_index[t[2]]
    });
    if split_page {
        v.push("a triangle spans two pages".into());
    }
    if !v.is_empty() {
        return Report {
            metrics: m,
            violations: v,
        };
    }

    let chart = charts_of(r, &tris);
    m.charts = chart.iter().copied().max().map_or(0, |c| c + 1);

    let (w, h) = (r.width as f32, r.height as f32);
    let texel = |k: usize| [r.uv1[k][0] * w, r.uv1[k][1] * h];

    // Winding, zero area, stretch and density, per triangle.
    let total3: f32 = tris
        .iter()
        .map(|t| tri_area3(r.positions[t[0]], r.positions[t[1]], r.positions[t[2]]))
        .sum();
    let tiny3 = total3 * 1e-9;
    let mut chart_sign = vec![0.0f64; m.charts as usize];
    let mut uv_area = Vec::with_capacity(tris.len());
    for (f, t) in tris.iter().enumerate() {
        let a = signed_area2(texel(t[0]), texel(t[1]), texel(t[2]));
        uv_area.push(a);
        chart_sign[chart[f] as usize] += a as f64;
    }
    let total_uv: f32 = uv_area.iter().map(|a| a.abs()).sum();
    let mean_density = (total_uv / total3.max(1e-30)).sqrt();
    let (mut flipped, mut zero) = (0, 0);
    let mut l2_sum = 0.0f64;
    let mut l2_weight = 0.0f64;
    let mut densities = Vec::with_capacity(tris.len());
    for (f, t) in tris.iter().enumerate() {
        let (p0, p1, p2) = (r.positions[t[0]], r.positions[t[1]], r.positions[t[2]]);
        let a3 = tri_area3(p0, p1, p2);
        if a3 <= tiny3 || r.atlas_index[t[0]] == u32::MAX {
            continue;
        }
        let a2 = uv_area[f];
        let d = (a2.abs() / a3).sqrt();
        if d < mean_density * 1e-3 {
            zero += 1;
            continue;
        }
        if (a2 as f64) * chart_sign[chart[f] as usize] < 0.0 {
            flipped += 1;
        }
        densities.push((d / mean_density, a3));
        if let Some((s1, s2)) = singular_values(p0, p1, p2, texel(t[0]), texel(t[1]), texel(t[2])) {
            let (g_big, g_small) = (mean_density / s2, mean_density / s1);
            l2_sum += ((g_big * g_big + g_small * g_small) / 2.0) as f64 * a2.abs() as f64;
            l2_weight += a2.abs() as f64;
        }
    }
    if flipped > 0 {
        v.push(format!("{flipped} triangles flipped against their chart"));
    }
    if zero > 0 {
        v.push(format!("{zero} triangles with no UV area"));
    }
    m.stretch = if l2_weight > 0.0 {
        (l2_sum / l2_weight).sqrt() as f32
    } else {
        0.0
    };
    m.density_spread = {
        densities.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f32 = densities.iter().map(|d| d.1).sum();
        let at = |q: f32| {
            let mut acc = 0.0;
            for &(d, a) in &densities {
                acc += a;
                if acc >= q * total {
                    return d;
                }
            }
            densities.last().map_or(1.0, |d| d.0)
        };
        if densities.is_empty() {
            1.0
        } else {
            at(0.95) / at(0.05).max(1e-30)
        }
    };
    let pos = chart_sign.iter().filter(|&&s| s > 0.0).count();
    let neg = chart_sign.iter().filter(|&&s| s < 0.0).count();
    m.orientation = match (pos, neg) {
        (_, 0) => 1,
        (0, _) => -1,
        _ => 0,
    };

    m.seam_length = seam_length(case, r);

    // Rasterise every page: overlap at texel centres, ownership for the gap.
    let (pw, ph) = (r.width as usize, r.height as usize);
    let gap_cap = 2 * opts.padding + 4;
    let mut overlapped = 0usize;
    let mut touched = 0usize;
    for page in 0..r.atlas_count {
        let on_page: Vec<usize> = (0..tris.len())
            .filter(|&f| r.atlas_index[tris[f][0]] == page)
            .collect();
        let mut hits = vec![0u8; pw * ph];
        let mut owner = vec![u32::MAX; pw * ph];
        let mut clash = false;
        for &f in &on_page {
            let t = tris[f];
            let q = [texel(t[0]), texel(t[1]), texel(t[2])];
            let x0 = q
                .iter()
                .map(|p| p[0])
                .fold(f32::MAX, f32::min)
                .floor()
                .max(0.0) as usize;
            let y0 = q
                .iter()
                .map(|p| p[1])
                .fold(f32::MAX, f32::min)
                .floor()
                .max(0.0) as usize;
            let x1 = (q.iter().map(|p| p[0]).fold(f32::MIN, f32::max).ceil() as usize).min(pw);
            let y1 = (q.iter().map(|p| p[1]).fold(f32::MIN, f32::max).ceil() as usize).min(ph);
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * pw + x;
                    if strictly_inside(&q, [x as f32 + 0.5, y as f32 + 0.5]) {
                        hits[i] = hits[i].saturating_add(1);
                    }
                    if tri_box_overlap(&q, x as f32 + 1e-3, y as f32 + 1e-3, 1.0 - 2e-3) {
                        let c = chart[f];
                        if owner[i] == u32::MAX {
                            owner[i] = c;
                        } else if owner[i] != c {
                            clash = true;
                        }
                    }
                }
            }
        }
        overlapped += hits.iter().filter(|&&n| n > 1).count();
        touched += owner.iter().filter(|&&o| o != u32::MAX).count();
        let gap = if clash {
            0
        } else {
            min_gap(&owner, pw, ph, gap_cap)
        };
        m.min_gap = m.min_gap.min(gap);
    }
    if overlapped > 0 {
        v.push(format!("{overlapped} texels covered by two triangles"));
    }
    if m.min_gap < opts.padding {
        v.push(format!(
            "charts {} texels apart, gutter is {}",
            m.min_gap, opts.padding
        ));
    }
    m.fill = touched as f32 / (pw * ph * r.atlas_count.max(1) as usize) as f32;
    Report {
        metrics: m,
        violations: v,
    }
}

/// A one-line summary of `m`.
pub fn row(m: &Metrics) -> String {
    let gap = if m.min_gap == u32::MAX {
        "-".to_string()
    } else {
        m.min_gap.to_string()
    };
    format!(
        "{:>5} {:>2}p {:>4}x{:<4} {:>8.2} {:>5.1}% {:>6.3} {:>6.2} {:>4} {:>3}",
        m.charts,
        m.pages,
        m.width,
        m.height,
        m.seam_length,
        m.fill * 100.0,
        m.stretch,
        m.density_spread,
        gap,
        m.orientation
    )
}

pub const ROW_HEADER: &str = "charts pg      atlas     seam   fill stretch spread  gap ori";

// ---- checks ----

/// Chart id per triangle: triangles that meet at a point with the same UV on
/// the same page are one chart (sharing an output vertex is the usual case, but
/// a mesh with split vertices can meet at equal positions and UVs instead).
fn charts_of(r: &UnwrapResult, tris: &[[usize; 3]]) -> Vec<u32> {
    let n_out = r.positions.len();
    let mut parent: Vec<usize> = (0..n_out).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut same_point: HashMap<([u32; 3], [u32; 2], u32), usize> = HashMap::new();
    for v in 0..n_out {
        let p = r.positions[v];
        let uv = r.uv1[v];
        let key = (
            [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()],
            [uv[0].to_bits(), uv[1].to_bits()],
            r.atlas_index[v],
        );
        let first = *same_point.entry(key).or_insert(v);
        let (a, b) = (find(&mut parent, first), find(&mut parent, v));
        parent[b] = a;
    }
    for t in tris {
        let a = find(&mut parent, t[0]);
        for &k in &t[1..] {
            let b = find(&mut parent, k);
            parent[b] = a;
        }
    }
    let mut ids = HashMap::new();
    tris.iter()
        .map(|t| {
            let root = find(&mut parent, t[0]);
            let next = ids.len() as u32;
            *ids.entry(root).or_insert(next)
        })
        .collect()
}

/// World length of interior input edges (two faces meet at equal positions)
/// whose sides have different UVs at either end.
fn seam_length(case: &Case, r: &UnwrapResult) -> f32 {
    let key = |p: [f32; 3]| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
    let mut edges: HashMap<([u32; 3], [u32; 3]), Vec<(usize, usize)>> = HashMap::new();
    for f in 0..case.indices.len() / 3 {
        for c in 0..3 {
            let a = key(case.positions[case.indices[f * 3 + c] as usize]);
            let b = key(case.positions[case.indices[f * 3 + (c + 1) % 3] as usize]);
            if a == b {
                continue;
            }
            edges
                .entry(if a < b { (a, b) } else { (b, a) })
                .or_default()
                .push((f, c));
        }
    }
    let uv_at = |f: usize, p: [u32; 3]| {
        (0..3)
            .map(|c| r.indices[f * 3 + c] as usize)
            .find(|&o| key(r.positions[o]) == p)
            .map(|o| (r.atlas_index[o], r.uv1[o]))
    };
    let same = |a: Option<(u32, [f32; 2])>, b: Option<(u32, [f32; 2])>| match (a, b) {
        (Some((pa, ua)), Some((pb, ub))) => {
            pa == pb && (ua[0] - ub[0]).abs() < 1e-6 && (ua[1] - ub[1]).abs() < 1e-6
        }
        _ => false,
    };
    let mut total = 0.0;
    for ((a, b), faces) in &edges {
        if faces.len() != 2 {
            continue;
        }
        let (f, g) = (faces[0].0, faces[1].0);
        if !(same(uv_at(f, *a), uv_at(g, *a)) && same(uv_at(f, *b), uv_at(g, *b))) {
            let pa = case.positions[case.indices[faces[0].0 * 3 + faces[0].1] as usize];
            let pb = case.positions[case.indices[faces[0].0 * 3 + (faces[0].1 + 1) % 3] as usize];
            total += dist3(pa, pb);
        }
    }
    total
}

/// Fewest empty texels between texels of two different charts, by a
/// chessboard-distance flood from every owned texel, capped at `cap`.
fn min_gap(owner: &[u32], w: usize, h: usize, cap: u32) -> u32 {
    let mut dist = vec![u32::MAX; w * h];
    let mut label = vec![u32::MAX; w * h];
    let mut queue = VecDeque::new();
    for (i, &o) in owner.iter().enumerate() {
        if o != u32::MAX {
            dist[i] = 0;
            label[i] = o;
            queue.push_back(i);
        }
    }
    let mut best = u32::MAX;
    while let Some(i) = queue.pop_front() {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        for dy in -1..=1i64 {
            for dx in -1..=1i64 {
                let (nx, ny) = (x + dx, y + dy);
                if (dx, dy) == (0, 0) || nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if label[j] == u32::MAX {
                    if dist[i] < cap {
                        dist[j] = dist[i] + 1;
                        label[j] = label[i];
                        queue.push_back(j);
                    }
                } else if label[j] != label[i] {
                    best = best.min(dist[i] + dist[j]);
                }
            }
        }
    }
    best.min(if best == u32::MAX { u32::MAX } else { cap })
}

fn strictly_inside(q: &[[f32; 2]; 3], p: [f32; 2]) -> bool {
    let area = signed_area2(q[0], q[1], q[2]);
    if area.abs() < 1e-12 {
        return false;
    }
    let e = 1e-5 * area.abs();
    let b0 = signed_area2(p, q[1], q[2]) * area.signum();
    let b1 = signed_area2(q[0], p, q[2]) * area.signum();
    let b2 = signed_area2(q[0], q[1], p) * area.signum();
    b0 > e && b1 > e && b2 > e
}

/// Separating-axis test of a triangle against the square `[x, x + s] x [y, y + s]`.
fn tri_box_overlap(q: &[[f32; 2]; 3], x: f32, y: f32, s: f32) -> bool {
    let corners = [[x, y], [x + s, y], [x, y + s], [x + s, y + s]];
    let mut axes = vec![[1.0, 0.0], [0.0, 1.0]];
    for k in 0..3 {
        let (a, b) = (q[k], q[(k + 1) % 3]);
        axes.push([b[1] - a[1], a[0] - b[0]]);
    }
    axes.iter().all(|ax| {
        let proj = |p: &[f32; 2]| p[0] * ax[0] + p[1] * ax[1];
        let (tmin, tmax) = q
            .iter()
            .map(proj)
            .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let (bmin, bmax) = corners
            .iter()
            .map(proj)
            .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
        tmax > bmin && bmax > tmin
    })
}

/// Singular values (largest first) of the map from a triangle's plane to its
/// texel-space image.
fn singular_values(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    q0: [f32; 2],
    q1: [f32; 2],
    q2: [f32; 2],
) -> Option<(f32, f32)> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let l1 = len3(e1);
    let n = cross3(e1, e2);
    if l1 < 1e-20 || len3(n) < 1e-20 {
        return None;
    }
    let x = scale3(e1, 1.0 / l1);
    let y = scale3(cross3(n, e1), 1.0 / len3(cross3(n, e1)));
    // Local coordinates of the corners: (0,0), (l1,0), (bx,by).
    let (bx, by) = (dot3(e2, x), dot3(e2, y));
    let (du1, du2) = (
        [q1[0] - q0[0], q1[1] - q0[1]],
        [q2[0] - q0[0], q2[1] - q0[1]],
    );
    // J * [[l1, bx], [0, by]] = [du1 du2]
    let (a, b) = (du1[0] / l1, (du2[0] - du1[0] / l1 * bx) / by);
    let (c, d) = (du1[1] / l1, (du2[1] - du1[1] / l1 * bx) / by);
    let s = a * a + b * b + c * c + d * d;
    let det = (a * d - b * c).abs();
    let disc = (s * s - 4.0 * det * det).max(0.0).sqrt();
    let s1 = ((s + disc) / 2.0).sqrt();
    let s2 = ((s - disc) / 2.0).max(0.0).sqrt();
    if s2 <= 0.0 { None } else { Some((s1, s2)) }
}

fn signed_area2(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
}

fn tri_area3(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    0.5 * len3(cross3(sub3(b, a), sub3(c, a)))
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    len3(sub3(a, b))
}

// ---- meshes ----

fn quad_positions() -> Vec<[f32; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
}

/// A unit cube on 8 shared corners: no normals, every edge welded.
fn cube_shared() -> Case {
    Case::bare("cube shared", cube_corners(0.0), cube_indices(0))
}

fn cube_corners(dx: f32) -> Vec<[f32; 3]> {
    let mut p = Vec::new();
    for z in [-0.5, 0.5] {
        for (x, y) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            p.push([x + dx, y, z]);
        }
    }
    p
}

fn cube_indices(base: u32) -> Vec<u32> {
    [
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3,
        1, 2, 6, 1, 6, 5,
    ]
    .iter()
    .map(|i| i + base)
    .collect()
}

/// Two unit cubes three units apart, one mesh.
fn two_cubes() -> Case {
    let mut p = cube_corners(-1.5);
    p.extend(cube_corners(1.5));
    let mut i = cube_indices(0);
    i.extend(cube_indices(8));
    Case::bare("two cubes", p, i)
}

/// A latitude-longitude sphere with single-vertex poles.
pub fn uv_sphere(radius: f32, seg: u32, rings: u32) -> Mesh {
    use std::f32::consts::{PI, TAU};
    let mut positions = vec![[0.0, 0.0, radius]];
    let mut normals = vec![[0.0, 0.0, 1.0]];
    for r in 1..rings {
        let th = r as f32 / rings as f32 * PI;
        for s in 0..seg {
            let ph = s as f32 / seg as f32 * TAU;
            let n = [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()];
            positions.push(scale3(n, radius));
            normals.push(n);
        }
    }
    positions.push([0.0, 0.0, -radius]);
    normals.push([0.0, 0.0, -1.0]);
    let south = positions.len() as u32 - 1;
    let ring = |r: u32, s: u32| 1 + (r - 1) * seg + s % seg;
    let mut indices = Vec::new();
    for s in 0..seg {
        indices.extend_from_slice(&[0, ring(1, s), ring(1, s + 1)]);
    }
    for r in 1..rings - 1 {
        for s in 0..seg {
            let (a, b, c, d) = (
                ring(r, s),
                ring(r + 1, s),
                ring(r + 1, s + 1),
                ring(r, s + 1),
            );
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    for s in 0..seg {
        indices.extend_from_slice(&[south, ring(rings - 1, s + 1), ring(rings - 1, s)]);
    }
    Mesh {
        positions,
        normals,
        indices,
    }
}

/// A 2 x 2 grid of `n` x `n` cells with a bumpy height.
fn height_field(n: u32) -> Mesh {
    let mut m = fixture::grid_plane(2.0, 2.0, n);
    for p in &mut m.positions {
        p[2] =
            0.25 * (3.0 * p[0]).sin() * (2.5 * p[1]).cos() + 0.1 * (7.0 * p[0] + 4.0 * p[1]).sin();
    }
    m.normals = smooth_normals(&m.positions, &m.indices);
    m
}

/// A helical ramp of two full turns: a planar projection along its axis
/// overlaps itself.
fn spiral_ramp() -> Case {
    use std::f32::consts::TAU;
    let (turns, seg, radial) = (2.0, 64u32, 3u32);
    let steps = (turns * seg as f32) as u32;
    let mut p = Vec::new();
    for s in 0..=steps {
        let a = s as f32 / seg as f32 * TAU;
        let z = s as f32 / seg as f32 * 0.6;
        for k in 0..=radial {
            let r = 0.5 + k as f32 / radial as f32;
            p.push([r * a.cos(), r * a.sin(), z]);
        }
    }
    let row = radial + 1;
    let mut i = Vec::new();
    for s in 0..steps {
        for k in 0..radial {
            let a = s * row + k;
            let (b, c, d) = (a + 1, a + row + 1, a + row);
            i.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    Case::bare("spiral ramp", p, i)
}

/// An L-shaped prism on shared corners, so caps and sides weld.
fn l_prism() -> Case {
    let outline = [
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [0.0, 2.0],
    ];
    let mut p = Vec::new();
    for z in [0.0, 0.5] {
        for o in outline {
            p.push([o[0], o[1], z]);
        }
    }
    let mut i: Vec<u32> = Vec::new();
    let cap = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
    for t in cap {
        i.extend_from_slice(&[t[0], t[2], t[1]]);
        i.extend_from_slice(&[t[0] + 6, t[1] + 6, t[2] + 6]);
    }
    for k in 0..6u32 {
        let n = (k + 1) % 6;
        i.extend_from_slice(&[k, n, n + 6, k, n + 6, k + 6]);
    }
    Case::bare("L prism", p, i)
}

/// A capped cylinder whose caps share the side's ring vertices.
fn cylinder(radius: f32, height: f32, seg: u32) -> Mesh {
    use std::f32::consts::TAU;
    let mut positions = Vec::new();
    for z in [0.0, height] {
        for s in 0..seg {
            let a = s as f32 / seg as f32 * TAU;
            positions.push([radius * a.cos(), radius * a.sin(), z]);
        }
    }
    positions.push([0.0, 0.0, 0.0]);
    positions.push([0.0, 0.0, height]);
    let (bot, top) = (2 * seg, 2 * seg + 1);
    let mut indices = Vec::new();
    for s in 0..seg {
        let n = (s + 1) % seg;
        indices.extend_from_slice(&[s, n, n + seg, s, n + seg, s + seg]);
        indices.extend_from_slice(&[bot, n, s]);
        indices.extend_from_slice(&[top, s + seg, n + seg]);
    }
    let normals = smooth_normals(&positions, &indices);
    Mesh {
        positions,
        normals,
        indices,
    }
}

/// A grid with zero-area triangles mixed in: a repeated index and three
/// collinear corners.
fn degenerate() -> Case {
    let m = fixture::grid_plane(1.0, 1.0, 4);
    let mut p = m.positions;
    let mut i = m.indices;
    i.extend_from_slice(&[0, 0, 1]);
    let base = p.len() as u32;
    p.extend_from_slice(&[[0.6, 0.6, 0.0], [0.7, 0.6, 0.0], [0.8, 0.6, 0.0]]);
    i.extend_from_slice(&[base, base + 1, base + 2]);
    i.extend_from_slice(&[5, 6, 5]);
    Case::bare("degenerate", p, i)
}

/// Three quads sharing one edge, like the pages of a book.
fn non_manifold() -> Case {
    let mut p = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let mut i = Vec::new();
    for k in 0..3 {
        let a = k as f32 / 3.0 * std::f32::consts::TAU;
        let (c, s) = (a.cos(), a.sin());
        let base = p.len() as u32;
        p.push([c, s, 0.0]);
        p.push([c, s, 1.0]);
        i.extend_from_slice(&[0, base, base + 1, 0, base + 1, 1]);
    }
    Case::bare("non-manifold", p, i)
}

/// A 1 x 0.005 ribbon.
fn thin_strip() -> Case {
    let n = 100u32;
    let mut p = Vec::new();
    for k in 0..=n {
        let x = k as f32 / n as f32;
        p.push([x, 0.0, 0.0]);
        p.push([x, 0.005, 0.0]);
    }
    let mut i = Vec::new();
    for k in 0..n {
        let a = 2 * k;
        i.extend_from_slice(&[a, a + 2, a + 3, a, a + 3, a + 1]);
    }
    Case::bare("thin strip", p, i)
}

/// Small deterministic generator for the irregular meshes.
struct Lcg(u64);

impl Lcg {
    /// Uniform in `[0, 1)`.
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `[-1, 1)`.
    fn signed(&mut self) -> f32 {
        self.next() * 2.0 - 1.0
    }
}

fn mesh_with_smooth_normals(positions: Vec<[f32; 3]>, indices: Vec<u32>) -> Mesh {
    let normals = smooth_normals(&positions, &indices);
    Mesh {
        positions,
        normals,
        indices,
    }
}

/// Quads of a `cols` x `rows` vertex grid, two triangles each.
fn grid_indices(cols: u32, rows: u32) -> Vec<u32> {
    let mut idx = Vec::new();
    for j in 0..rows - 1 {
        for i in 0..cols - 1 {
            let a = j * cols + i;
            idx.extend_from_slice(&[a, a + 1, a + cols + 1, a, a + cols + 1, a + cols]);
        }
    }
    idx
}

/// A 4 x 4 sheet of `n` x `n` cells under three crossing waves: saddles and
/// ridges everywhere, curved in both directions.
fn wavy_sheet(n: u32) -> Mesh {
    let mut p = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (x, y) = (
                i as f32 / n as f32 * 4.0 - 2.0,
                j as f32 / n as f32 * 4.0 - 2.0,
            );
            let z = 0.35 * (2.1 * x).sin() * (1.7 * y).cos()
                + 0.15 * (5.3 * x + 3.1 * y).sin()
                + 0.08 * (9.0 * y - 4.0 * x).cos();
            p.push([x, y, z]);
        }
    }
    mesh_with_smooth_normals(p, grid_indices(n + 1, n + 1))
}

/// An icosphere pushed in and out by overlapping waves: an organic shape with
/// no symmetry for the charts to follow.
fn blob() -> Mesh {
    let base = fixture::icosphere(1.0, 4);
    let p = base
        .positions
        .iter()
        .map(|&d| {
            let r = 1.0
                + 0.25 * (3.0 * d[0]).sin() * (2.0 * d[1] + 1.0).sin()
                + 0.15 * (5.0 * d[2] + 2.0 * d[0]).sin()
                + 0.08 * (9.0 * d[0] - 7.0 * d[1] + 3.0 * d[2]).sin();
            scale3(d, r)
        })
        .collect();
    mesh_with_smooth_normals(p, base.indices)
}

/// A torus whose tube swells and pinches as it goes round.
fn bumpy_torus(nu: u32, nv: u32) -> Mesh {
    use std::f32::consts::TAU;
    let mut p = Vec::new();
    for i in 0..nu {
        let u = i as f32 / nu as f32 * TAU;
        for j in 0..nv {
            let v = j as f32 / nv as f32 * TAU;
            let minor = 0.4 * (1.0 + 0.3 * (5.0 * u).sin() * (3.0 * v).cos());
            let r = 1.2 + minor * v.cos();
            p.push([r * u.cos(), r * u.sin(), minor * v.sin()]);
        }
    }
    let mut idx = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let at = |a: u32, b: u32| (a % nu) * nv + (b % nv);
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            idx.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    mesh_with_smooth_normals(p, idx)
}

/// A tube around a trefoil knot: long, winding, and passing close to itself.
fn trefoil_knot(segments: u32, sides: u32) -> Mesh {
    use std::f32::consts::TAU;
    let curve = |t: f32| {
        [
            t.sin() + 2.0 * (2.0 * t).sin(),
            t.cos() - 2.0 * (2.0 * t).cos(),
            -(3.0 * t).sin(),
        ]
    };
    let mut p = Vec::new();
    for s in 0..segments {
        let t = s as f32 / segments as f32 * TAU;
        let c = curve(t);
        let ahead = curve(t + 1e-3);
        let tangent = normalise3(sub3(ahead, c));
        // A frame from the tangent and the z axis: the knot never runs along z,
        // and the frame closes up because it depends only on `t`.
        let n = normalise3(cross3(tangent, [0.0, 0.0, 1.0]));
        let b = cross3(tangent, n);
        for k in 0..sides {
            let a = k as f32 / sides as f32 * TAU;
            let off = add3(scale3(n, 0.4 * a.cos()), scale3(b, 0.4 * a.sin()));
            p.push(add3(c, off));
        }
    }
    let mut idx = Vec::new();
    for s in 0..segments {
        for k in 0..sides {
            let at = |a: u32, b: u32| (a % segments) * sides + (b % sides);
            let (a, b, c, d) = (at(s, k), at(s + 1, k), at(s + 1, k + 1), at(s, k + 1));
            idx.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    mesh_with_smooth_normals(p, idx)
}

/// A low-poly rock: an icosphere with jittered corners and a flat normal per
/// face, so every edge is a normal seam.
fn rock(seed: u64) -> Mesh {
    let base = fixture::icosphere(1.0, 2);
    let mut rng = Lcg(seed);
    let corners: Vec<[f32; 3]> = base
        .positions
        .iter()
        .map(|&d| {
            let r = 0.75 + 0.5 * rng.next();
            let j = [rng.signed() * 0.1, rng.signed() * 0.1, rng.signed() * 0.1];
            add3(scale3(d, r), j)
        })
        .collect();
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for t in base.indices.chunks_exact(3) {
        let (a, b, c) = (
            corners[t[0] as usize],
            corners[t[1] as usize],
            corners[t[2] as usize],
        );
        let n = normalise3(cross3(sub3(b, a), sub3(c, a)));
        for q in [a, b, c] {
            indices.push(positions.len() as u32);
            positions.push(q);
            normals.push(n);
        }
    }
    Mesh {
        positions,
        normals,
        indices,
    }
}

/// Irregular terrain: jittered vertices, a random diagonal per cell, rolling
/// hills and a near-vertical cliff across the middle. Each vertex moves up to
/// `jitter` cells; at 0.4 a few triangles turn over, so the surface folds onto
/// itself in places, as a badly built mesh can.
fn jittered_terrain(n: u32, jitter: f32, seed: u64) -> Mesh {
    let mut rng = Lcg(seed);
    let cell = 6.0 / n as f32;
    let mut p = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let interior = i > 0 && j > 0 && i < n && j < n;
            let jit = if interior { jitter * cell } else { 0.0 };
            let x = i as f32 * cell - 3.0 + rng.signed() * jit;
            let y = j as f32 * cell - 3.0 + rng.signed() * jit;
            let hills = 0.3 * (1.3 * x).sin() * (0.9 * y).cos() + 0.12 * (3.1 * x + 2.3 * y).sin();
            let cliff = 0.9 / (1.0 + (-(x - 0.4 * y) * 12.0).exp());
            p.push([x, y, hills + cliff]);
        }
    }
    let cols = n + 1;
    let mut idx = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = j * cols + i;
            let (b, c, d) = (a + 1, a + cols + 1, a + cols);
            if rng.next() < 0.5 {
                idx.extend_from_slice(&[a, b, c, a, c, d]);
            } else {
                idx.extend_from_slice(&[a, b, d, b, c, d]);
            }
        }
    }
    mesh_with_smooth_normals(p, idx)
}

/// A sphere with a dozen round holes punched in it: many separate boundaries.
fn holey_sphere(seed: u64) -> Mesh {
    let m = uv_sphere(1.0, 48, 24);
    let mut rng = Lcg(seed);
    let holes: Vec<([f32; 3], f32)> = (0..12)
        .map(|_| {
            let d = normalise3([rng.signed(), rng.signed(), rng.signed()]);
            (d, 0.85 + 0.1 * rng.next())
        })
        .collect();
    let mut idx = Vec::new();
    for t in m.indices.chunks_exact(3) {
        let c = normalise3(add3(
            add3(m.positions[t[0] as usize], m.positions[t[1] as usize]),
            m.positions[t[2] as usize],
        ));
        if holes.iter().all(|(d, cos)| dot3(c, *d) < *cos) {
            idx.extend_from_slice(t);
        }
    }
    Mesh {
        positions: m.positions,
        normals: m.normals,
        indices: idx,
    }
}

/// A Mobius strip: one side, so no chart can be wound the same way all round.
fn mobius_strip(segments: u32, across: u32) -> Case {
    use std::f32::consts::TAU;
    let mut p = Vec::new();
    for s in 0..segments {
        let t = s as f32 / segments as f32 * TAU;
        for k in 0..=across {
            let w = (k as f32 / across as f32 - 0.5) * 0.8;
            let r = 1.5 + w * (t / 2.0).cos();
            p.push([r * t.cos(), r * t.sin(), w * (t / 2.0).sin()]);
        }
    }
    let row = across + 1;
    let mut idx = Vec::new();
    for s in 0..segments {
        for k in 0..across {
            let a = s * row + k;
            let (b, c, d) = if s + 1 < segments {
                (a + 1, a + row + 1, a + row)
            } else {
                // The last row joins the first turned over.
                (a + 1, across - k - 1, across - k)
            };
            idx.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    Case::bare("mobius strip", p, idx)
}

/// A gear: a toothed outline extruded, on shared corners, with the caps fanned
/// from the centre. Many small planar faces meeting at right angles.
fn gear(teeth: u32) -> Case {
    use std::f32::consts::TAU;
    let mut outline = Vec::new();
    for t in 0..teeth {
        let a = t as f32 / teeth as f32 * TAU;
        let step = TAU / teeth as f32;
        for (f, r) in [(0.0, 1.0), (0.2, 1.25), (0.45, 1.25), (0.65, 1.0)] {
            let b = a + f * step;
            outline.push([r * b.cos(), r * b.sin()]);
        }
    }
    let n = outline.len() as u32;
    let mut p = Vec::new();
    for z in [0.0f32, 0.3] {
        for o in &outline {
            p.push([o[0], o[1], z]);
        }
    }
    p.push([0.0, 0.0, 0.0]);
    p.push([0.0, 0.0, 0.3]);
    let (bot, top) = (2 * n, 2 * n + 1);
    let mut idx = Vec::new();
    for k in 0..n {
        let m = (k + 1) % n;
        idx.extend_from_slice(&[k, m, m + n, k, m + n, k + n]);
        idx.extend_from_slice(&[bot, m, k]);
        idx.extend_from_slice(&[top, k + n, m + n]);
    }
    Case::bare("gear", p, idx)
}

/// A square bar twisted a half turn along its length, with smooth normals
/// within each side and hard edges between sides.
fn twisted_bar(segments: u32) -> Mesh {
    use std::f32::consts::PI;
    let corners = [[-0.3f32, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]];
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    // Each side gets its own vertices so the edges between sides stay hard.
    for side in 0..4 {
        let (a, b) = (corners[side], corners[(side + 1) % 4]);
        let base = positions.len() as u32;
        for s in 0..=segments {
            let t = s as f32 / segments as f32;
            let (sn, cs) = (t * PI).sin_cos();
            let turn = |q: [f32; 2]| [q[0] * cs - q[1] * sn, q[0] * sn + q[1] * cs, t * 4.0];
            positions.push(turn(a));
            positions.push(turn(b));
        }
        for s in 0..segments {
            let a0 = base + 2 * s;
            indices.extend_from_slice(&[a0, a0 + 1, a0 + 3, a0, a0 + 3, a0 + 2]);
        }
    }
    let normals = smooth_normals(&positions, &indices);
    Mesh {
        positions,
        normals,
        indices,
    }
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn normalise3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 0.0 {
        scale3(a, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0f32; 3]; positions.len()];
    for t in indices.chunks_exact(3) {
        let n = cross3(
            sub3(positions[t[1] as usize], positions[t[0] as usize]),
            sub3(positions[t[2] as usize], positions[t[0] as usize]),
        );
        for &k in t {
            for c in 0..3 {
                acc[k as usize][c] += n[c];
            }
        }
    }
    acc.iter()
        .map(|n| {
            let l = len3(*n);
            if l > 0.0 {
                scale3(*n, 1.0 / l)
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}
