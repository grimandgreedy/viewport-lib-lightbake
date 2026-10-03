//! Cutting the surface into charts.
//!
//! Faces are first grouped into planar regions (edge-connected faces with the
//! same normal), which are always taken whole. A region whose every neighbour
//! bends 90 degrees or more away is a chart on its own. The rest are grown from
//! seeds: a chart takes the neighbouring region with the lowest cost (normal
//! deviation from the chart, normal seams crossed, the boundary's shape) until
//! nothing left is cheap enough. A region only joins if every face of the chart
//! still faces the chart's projection plane, so a chart never folds when
//! projected flat. Small or enclosed charts are then merged into neighbours,
//! and any chart whose projected boundary crosses itself is split in two.

use super::mesh::{NONE, Topology, dot, len, normalise, plane_basis, sub};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};

const NORMAL_DEVIATION_WEIGHT: f32 = 2.0;
const ROUNDNESS_WEIGHT: f32 = 0.01;
const STRAIGHTNESS_WEIGHT: f32 = 6.0;
const NORMAL_SEAM_WEIGHT: f32 = 4.0;
/// A region this far off a chart's normal (`1 - cos`, about 73 degrees) never
/// joins it.
const MAX_NORMAL_DEVIATION: f32 = 0.707;
/// Smallest cosine allowed between a face and its chart's normal; below it the
/// face would flatten to almost nothing.
const MIN_FACING: f32 = 0.01;
/// Face normals at least this close across an edge share a planar region.
const COPLANAR: f32 = 1.0 - 1e-4;
/// Charts whose normals are at least this close may merge.
const MERGE_FACING: f32 = 0.5;
/// How many of a chart's best-fitting faces are considered as its new seed.
const SEED_CANDIDATES: usize = 10;

/// Cut the non-degenerate faces into charts. Returns face lists.
pub(super) fn charts(
    positions: &[[f32; 3]],
    indices: &[u32],
    topo: &Topology,
    max_cost: f32,
    have_normals: bool,
) -> Vec<Vec<u32>> {
    let mut s = Segmenter::new(positions, indices, topo, have_normals);
    s.planar_charts();
    let first_clustered = s.charts.len();
    s.place_seeds(max_cost * 0.5);
    s.relocate_seeds(first_clustered);
    s.reset(first_clustered);
    let mut heap = BinaryHeap::new();
    for c in first_clustered..s.charts.len() {
        let seed = s.charts[c].as_ref().unwrap().seed;
        s.add_region(c, seed, &mut heap);
    }
    s.grow(&mut heap, max_cost);
    s.place_seeds(max_cost * 0.5);
    s.merge();
    s.finish()
}

#[derive(Clone, Copy, PartialEq)]
struct Cost(f32);

impl Eq for Cost {}

impl PartialOrd for Cost {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Cost {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Candidate queue entries: cost when queued, chart, region. Lowest first.
type Queue = BinaryHeap<Reverse<(Cost, usize, u32)>>;

struct Region {
    faces: Vec<u32>,
    area: f32,
    normal: [f32; 3],
}

#[derive(Default)]
struct Chart {
    faces: Vec<u32>,
    seed: u32,
    /// Grown from a seed (as opposed to a whole planar region).
    clustered: bool,
    area: f32,
    boundary: f32,
    normal_sum: [f32; 3],
    normal: [f32; 3],
    /// Normal the facing bound was last measured against, and the smallest
    /// cosine between it and any face of the chart.
    reference: [f32; 3],
    min_facing: f32,
    centroid_sum: [f32; 3],
    failed: HashSet<u32>,
}

struct Segmenter<'a> {
    positions: &'a [[f32; 3]],
    indices: &'a [u32],
    topo: &'a Topology,
    have_normals: bool,
    region_of: Vec<u32>,
    regions: Vec<Region>,
    /// Regions by area, largest first: the order seeds are taken in.
    seed_order: Vec<u32>,
    seed_cursor: usize,
    face_chart: Vec<u32>,
    charts: Vec<Option<Chart>>,
    /// Scratch set membership: a face is in the set when its mark equals `stamp`.
    mark: Vec<u32>,
    stamp: u32,
}

impl<'a> Segmenter<'a> {
    fn new(
        positions: &'a [[f32; 3]],
        indices: &'a [u32],
        topo: &'a Topology,
        have_normals: bool,
    ) -> Self {
        let faces = indices.len() / 3;
        let mut region_of = vec![NONE; faces];
        let mut regions = Vec::new();
        let mut stack = Vec::new();
        for f in 0..faces {
            if topo.degenerate[f] || region_of[f] != NONE {
                continue;
            }
            let id = regions.len() as u32;
            let normal = topo.face_normal[f];
            let mut region = Region {
                faces: Vec::new(),
                area: 0.0,
                normal,
            };
            region_of[f] = id;
            stack.push(f);
            while let Some(g) = stack.pop() {
                region.faces.push(g as u32);
                region.area += topo.face_area[g];
                for he in g * 3..g * 3 + 3 {
                    let o = topo.opposite[he];
                    if o == NONE {
                        continue;
                    }
                    let h = o as usize / 3;
                    if region_of[h] == NONE && dot(topo.face_normal[h], normal) >= COPLANAR {
                        region_of[h] = id;
                        stack.push(h);
                    }
                }
            }
            region.faces.sort_unstable();
            regions.push(region);
        }
        let mut seed_order: Vec<u32> = (0..regions.len() as u32).collect();
        seed_order.sort_by(|&a, &b| {
            regions[b as usize]
                .area
                .total_cmp(&regions[a as usize].area)
                .then(a.cmp(&b))
        });
        Segmenter {
            positions,
            indices,
            topo,
            have_normals,
            region_of,
            regions,
            seed_order,
            seed_cursor: 0,
            face_chart: vec![NONE; faces],
            charts: Vec::new(),
            mark: vec![0; faces],
            stamp: 0,
        }
    }

    fn across(&self, he: usize) -> Option<usize> {
        let o = self.topo.opposite[he];
        (o != NONE).then_some(o as usize / 3)
    }

    fn edge_length(&self, he: usize) -> f32 {
        let next = he - he % 3 + (he + 1) % 3;
        len(sub(
            self.positions[self.indices[he] as usize],
            self.positions[self.indices[next] as usize],
        ))
    }

    fn face_centre(&self, f: usize) -> [f32; 3] {
        let mut c = [0.0; 3];
        for k in 0..3 {
            let p = self.positions[self.indices[f * 3 + k] as usize];
            for i in 0..3 {
                c[i] += p[i] / 3.0;
            }
        }
        c
    }

    /// Whether the edge between `he`'s face and the face across counts as a
    /// normal seam, and how strongly (0 none, up to 1 for a right angle).
    fn seam(&self, he: usize, across: usize) -> f32 {
        let f = he / 3;
        let bend =
            || 1.0 - dot(self.topo.face_normal[f], self.topo.face_normal[across]).clamp(0.0, 1.0);
        if self.have_normals {
            if self.topo.normal_seam[he] {
                bend()
            } else {
                0.0
            }
        } else if self.region_of[f] != self.region_of[across] {
            bend()
        } else {
            0.0
        }
    }

    /// Regions bounded only by mesh boundary or by edges bending 90 degrees or
    /// more become charts outright.
    fn planar_charts(&mut self) {
        for r in 0..self.regions.len() {
            let normal = self.regions[r].normal;
            let sharp = self.regions[r].faces.iter().all(|&f| {
                (f as usize * 3..f as usize * 3 + 3).all(|he| match self.across(he) {
                    None => true,
                    Some(g) => {
                        self.region_of[g] == r as u32
                            || dot(self.topo.face_normal[g], normal) <= 1e-4
                    }
                })
            });
            if sharp {
                let c = self.new_chart(false);
                let mut scratch = BinaryHeap::new();
                self.add_region(c, r as u32, &mut scratch);
            }
        }
    }

    fn new_chart(&mut self, clustered: bool) -> usize {
        self.charts.push(Some(Chart {
            clustered,
            ..Default::default()
        }));
        self.charts.len() - 1
    }

    fn chart(&self, c: usize) -> &Chart {
        self.charts[c].as_ref().expect("live chart")
    }

    fn chart_mut(&mut self, c: usize) -> &mut Chart {
        self.charts[c].as_mut().expect("live chart")
    }

    fn region_free(&self, r: u32) -> bool {
        self.face_chart[self.regions[r as usize].faces[0] as usize] == NONE
    }

    /// Create charts from the largest free regions, each grown alone up to
    /// `threshold`, until every face is in a chart.
    fn place_seeds(&mut self, threshold: f32) {
        self.seed_cursor = 0;
        while let Some(r) = self.next_free_region() {
            let c = self.new_chart(true);
            self.chart_mut(c).seed = r;
            let mut heap = BinaryHeap::new();
            self.add_region(c, r, &mut heap);
            self.grow(&mut heap, threshold);
        }
    }

    fn next_free_region(&mut self) -> Option<u32> {
        while self.seed_cursor < self.seed_order.len() {
            let r = self.seed_order[self.seed_cursor];
            if self.region_free(r) {
                return Some(r);
            }
            self.seed_cursor += 1;
        }
        None
    }

    /// Cost of adding region `r` to chart `c`, or infinity if it may not join.
    fn cost(&self, c: usize, r: u32) -> f32 {
        let chart = self.chart(c);
        let region = &self.regions[r as usize];
        let deviation = (1.0 - dot(region.normal, chart.normal)).min(1.0);
        if deviation >= MAX_NORMAL_DEVIATION {
            return f32::INFINITY;
        }
        let (mut out, mut inside, mut seam_total, mut seam) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for &f in &region.faces {
            for he in f as usize * 3..f as usize * 3 + 3 {
                let l = self.edge_length(he);
                match self.across(he) {
                    None => out += l,
                    Some(g) if self.region_of[g] == r => {}
                    Some(g) if self.face_chart[g] == c as u32 => {
                        inside += l;
                        seam_total += l;
                        seam += l * self.seam(he, g);
                    }
                    Some(_) => out += l,
                }
            }
        }
        let area = chart.area + region.area;
        let boundary = (chart.boundary + out - inside).max(0.0);
        let roundness = if chart.area > 0.0 && boundary > 0.0 {
            1.0 - (chart.boundary * chart.boundary / chart.area) / (boundary * boundary / area)
        } else {
            0.0
        };
        let straightness = if out + inside > 0.0 {
            ((out - inside) / (out + inside)).min(0.0)
        } else {
            0.0
        };
        let normal_seam = if seam > 0.0 { seam / seam_total } else { 0.0 };
        NORMAL_DEVIATION_WEIGHT * deviation
            + ROUNDNESS_WEIGHT * roundness
            + STRAIGHTNESS_WEIGHT * straightness
            + NORMAL_SEAM_WEIGHT * normal_seam
    }

    /// Add region `r` to chart `c` if every face of the result still faces the
    /// new chart normal, and queue the free regions next to it. Returns whether
    /// it joined.
    fn add_region(&mut self, c: usize, r: u32, heap: &mut Queue) -> bool {
        let region = &self.regions[r as usize];
        let chart = self.chart(c);
        let sum = add3(chart.normal_sum, scale3(region.normal, region.area));
        let normal = normalise(sum);
        let facing = |n: [f32; 3]| {
            region
                .faces
                .iter()
                .map(|&f| dot(self.topo.face_normal[f as usize], n))
                .fold(f32::MAX, f32::min)
        };
        let (reference, min_facing) = if chart.faces.is_empty() {
            (normal, facing(normal))
        } else {
            if facing(normal) <= MIN_FACING {
                return false;
            }
            let drift = len(sub(normal, chart.reference));
            if chart.min_facing - drift > MIN_FACING {
                (
                    chart.reference,
                    chart.min_facing.min(facing(chart.reference)),
                )
            } else {
                let all = chart
                    .faces
                    .iter()
                    .map(|&f| dot(self.topo.face_normal[f as usize], normal))
                    .fold(f32::MAX, f32::min);
                if all <= MIN_FACING {
                    return false;
                }
                (normal, all.min(facing(normal)))
            }
        };

        let mut delta = 0.0;
        let mut centre = [0.0; 3];
        for &f in &region.faces {
            for he in f as usize * 3..f as usize * 3 + 3 {
                let l = self.edge_length(he);
                match self.across(he) {
                    None => delta += l,
                    Some(g) if self.region_of[g] == r => {}
                    Some(g) if self.face_chart[g] == c as u32 => delta -= l,
                    Some(_) => delta += l,
                }
            }
            centre = add3(centre, self.face_centre(f as usize));
        }
        let area = region.area;
        let faces = region.faces.clone();
        for &f in &faces {
            self.face_chart[f as usize] = c as u32;
        }
        let chart = self.chart_mut(c);
        chart.faces.extend_from_slice(&faces);
        chart.area += area;
        chart.boundary = (chart.boundary + delta).max(0.0);
        chart.normal_sum = sum;
        chart.normal = normal;
        chart.reference = reference;
        chart.min_facing = min_facing;
        chart.centroid_sum = add3(chart.centroid_sum, centre);

        let mut queued: Vec<u32> = Vec::new();
        for &f in &faces {
            for he in f as usize * 3..f as usize * 3 + 3 {
                let Some(g) = self.across(he) else { continue };
                let rg = self.region_of[g];
                if self.face_chart[g] != NONE
                    || queued.contains(&rg)
                    || self.chart(c).failed.contains(&rg)
                {
                    continue;
                }
                queued.push(rg);
                let cost = self.cost(c, rg);
                if cost.is_finite() {
                    heap.push(Reverse((Cost(cost), c, rg)));
                }
            }
        }
        true
    }

    /// Take the cheapest queued candidate, over all charts in `heap`, until the
    /// cheapest costs more than `threshold`. A queued cost can be stale: it is
    /// recomputed when it reaches the front, and requeued if it went up.
    fn grow(&mut self, heap: &mut Queue, threshold: f32) {
        while let Some(Reverse((Cost(queued), c, r))) = heap.pop() {
            if !self.region_free(r) || self.charts[c].is_none() || self.chart(c).failed.contains(&r)
            {
                continue;
            }
            let cost = self.cost(c, r);
            if !cost.is_finite() {
                continue;
            }
            if cost > queued + 1e-5 {
                heap.push(Reverse((Cost(cost), c, r)));
                continue;
            }
            if cost > threshold {
                break;
            }
            if !self.add_region(c, r, heap) {
                self.chart_mut(c).failed.insert(r);
            }
        }
    }

    /// Move each grown chart's seed to the most central of its best-fitting
    /// faces.
    fn relocate_seeds(&mut self, first: usize) {
        for c in first..self.charts.len() {
            let chart = self.chart(c);
            let n = chart.faces.len() as f32;
            let centroid = scale3(chart.centroid_sum, 1.0 / n);
            let mut best: Vec<(f32, u32)> = chart
                .faces
                .iter()
                .map(|&f| {
                    (
                        1.0 - dot(self.topo.face_normal[f as usize], chart.normal),
                        f,
                    )
                })
                .collect();
            best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            best.truncate(SEED_CANDIDATES);
            let seed = best
                .iter()
                .map(|&(_, f)| {
                    let d = len(sub(self.face_centre(f as usize), centroid));
                    (d, f)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                .map(|(_, f)| f)
                .unwrap();
            self.chart_mut(c).seed = self.region_of[seed as usize];
        }
    }

    /// Empty every chart from `first` on, keeping its seed.
    fn reset(&mut self, first: usize) {
        for c in first..self.charts.len() {
            let chart = self.charts[c].take().unwrap();
            for &f in &chart.faces {
                self.face_chart[f as usize] = NONE;
            }
            self.charts[c] = Some(Chart {
                seed: chart.seed,
                clustered: true,
                ..Default::default()
            });
        }
    }

    /// Merge charts into neighbours that nearly enclose them, or that they
    /// share much of their boundary with, while the result stays valid.
    fn merge(&mut self) {
        loop {
            let mut merged = false;
            for c in (0..self.charts.len()).rev() {
                if self.charts[c].is_none() || !self.chart(c).clustered {
                    continue;
                }
                let (external, shared) = self.shared_boundaries(c);
                let chart = self.chart(c);
                let candidates: Vec<usize> = shared
                    .iter()
                    .filter(|&&(c2, along, along_no_seams, edges)| {
                        let other = self.chart(c2);
                        if !other.clustered || dot(other.normal, chart.normal) < MERGE_FACING {
                            return false;
                        }
                        (along_no_seams > 0.0
                            && chart.faces.len() > 1
                            && other.faces.len() == 1
                            && other.area <= chart.area * 0.1)
                            || (other.faces.len() == 2 && edges >= 2)
                            || (along_no_seams > 0.0
                                && (along_no_seams - other.boundary).abs()
                                    <= 1e-4 * other.boundary.max(1e-30))
                            || along > 0.2 * (chart.boundary - external).max(0.0)
                            || along > 0.75 * other.boundary
                    })
                    .map(|e| e.0)
                    .collect();
                for c2 in candidates {
                    if self.try_merge(c, c2) {
                        merged = true;
                        break;
                    }
                }
                if merged {
                    break;
                }
            }
            if !merged {
                break;
            }
        }
    }

    /// Mesh-boundary length of chart `c`, and per neighbouring chart (highest id
    /// first): shared length not on a normal seam, shared length, and the
    /// number of shared edges.
    fn shared_boundaries(&self, c: usize) -> (f32, Vec<(usize, f32, f32, u32)>) {
        let mut external = 0.0;
        let mut shared: Vec<(usize, f32, f32, u32)> = Vec::new();
        for &f in &self.chart(c).faces {
            for he in f as usize * 3..f as usize * 3 + 3 {
                let l = self.edge_length(he);
                let Some(g) = self.across(he) else {
                    external += l;
                    continue;
                };
                let c2 = self.face_chart[g];
                if c2 == c as u32 {
                    continue;
                }
                let seam = self.seam(he, g) > 0.0;
                let entry = match shared.iter_mut().find(|e| e.0 == c2 as usize) {
                    Some(e) => e,
                    None => {
                        shared.push((c2 as usize, 0.0, 0.0, 0));
                        shared.last_mut().unwrap()
                    }
                };
                if !seam {
                    entry.1 += l;
                }
                entry.2 += l;
                entry.3 += 1;
            }
        }
        shared.sort_by(|a, b| b.0.cmp(&a.0));
        (external, shared)
    }

    /// Merge chart `b` into `a` if the result still projects without folding.
    fn try_merge(&mut self, a: usize, b: usize) -> bool {
        let (ca, cb) = (self.chart(a), self.chart(b));
        let normal = normalise(add3(ca.normal_sum, cb.normal_sum));
        let faces: Vec<u32> = ca.faces.iter().chain(&cb.faces).copied().collect();
        let facing = faces
            .iter()
            .map(|&f| dot(self.topo.face_normal[f as usize], normal))
            .fold(f32::MAX, f32::min);
        if facing <= MIN_FACING || self.boundary_crosses(&faces, normal) {
            return false;
        }
        let cb = self.charts[b].take().unwrap();
        for &f in &cb.faces {
            self.face_chart[f as usize] = a as u32;
        }
        let boundary = self.boundary_length(&faces);
        let ca = self.chart_mut(a);
        ca.faces = faces;
        ca.area += cb.area;
        ca.boundary = boundary;
        ca.normal_sum = add3(ca.normal_sum, cb.normal_sum);
        ca.normal = normal;
        ca.reference = normal;
        ca.min_facing = facing;
        ca.centroid_sum = add3(ca.centroid_sum, cb.centroid_sum);
        true
    }

    fn mark_set(&mut self, faces: &[u32]) -> u32 {
        self.stamp += 1;
        for &f in faces {
            self.mark[f as usize] = self.stamp;
        }
        self.stamp
    }

    fn boundary_length(&mut self, faces: &[u32]) -> f32 {
        let stamp = self.mark_set(faces);
        let mut total = 0.0;
        for &f in faces {
            for he in f as usize * 3..f as usize * 3 + 3 {
                if self.across(he).is_none_or(|g| self.mark[g] != stamp) {
                    total += self.edge_length(he);
                }
            }
        }
        total
    }

    /// Whether the boundary of `faces`, projected onto the plane normal to
    /// `normal`, crosses itself.
    fn boundary_crosses(&mut self, faces: &[u32], normal: [f32; 3]) -> bool {
        let stamp = self.mark_set(faces);
        let (t, b) = plane_basis(normal);
        let mut segments = Vec::new();
        for &f in faces {
            for he in f as usize * 3..f as usize * 3 + 3 {
                if self.across(he).is_some_and(|g| self.mark[g] == stamp) {
                    continue;
                }
                let next = he - he % 3 + (he + 1) % 3;
                let (va, vb) = (self.indices[he] as usize, self.indices[next] as usize);
                let (pa, pb) = (self.positions[va], self.positions[vb]);
                segments.push(Segment {
                    a: [dot(pa, t) as f64, dot(pa, b) as f64],
                    b: [dot(pb, t) as f64, dot(pb, b) as f64],
                    ends: [self.topo.weld[va], self.topo.weld[vb]],
                });
            }
        }
        segments_cross(&segments)
    }

    /// Split every chart whose projected boundary crosses itself, then return
    /// the charts' face lists.
    fn finish(mut self) -> Vec<Vec<u32>> {
        let charts: Vec<Chart> = std::mem::take(&mut self.charts)
            .into_iter()
            .flatten()
            .collect();
        let mut out = Vec::with_capacity(charts.len());
        for chart in charts {
            self.split_until_valid(chart.faces, chart.normal, &mut out);
        }
        out
    }

    fn split_until_valid(&mut self, faces: Vec<u32>, normal: [f32; 3], out: &mut Vec<Vec<u32>>) {
        if faces.len() <= 1 || !self.boundary_crosses(&faces, normal) {
            out.push(faces);
            return;
        }
        let (a, b) = self.bisect(&faces);
        for half in [a, b] {
            let n = self.area_normal(&half);
            self.split_until_valid(half, n, out);
        }
    }

    fn area_normal(&self, faces: &[u32]) -> [f32; 3] {
        let mut n = [0.0; 3];
        for &f in faces {
            n = add3(
                n,
                scale3(
                    self.topo.face_normal[f as usize],
                    self.topo.face_area[f as usize],
                ),
            );
        }
        normalise(n)
    }

    /// Split a connected face set in two by growing from two far-apart faces
    /// at once.
    fn bisect(&mut self, faces: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let far = |s: &mut Self, from: u32| *s.flood(faces, &[from]).last().unwrap();
        let a = far(self, faces[0]);
        let b = far(self, a);
        let stamp = self.mark_set(faces);
        let side_stamp = stamp + 1;
        let other_stamp = stamp + 2;
        self.stamp += 2;
        let mut queue = std::collections::VecDeque::from([(a, side_stamp), (b, other_stamp)]);
        self.mark[a as usize] = side_stamp;
        self.mark[b as usize] = other_stamp;
        while let Some((f, side)) = queue.pop_front() {
            for he in f as usize * 3..f as usize * 3 + 3 {
                if let Some(g) = self.across(he) {
                    if self.mark[g] == stamp {
                        self.mark[g] = side;
                        queue.push_back((g as u32, side));
                    }
                }
            }
        }
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for &f in faces {
            if self.mark[f as usize] == other_stamp {
                second.push(f);
            } else {
                first.push(f);
            }
        }
        if second.is_empty() {
            second.push(first.pop().unwrap());
        }
        (first, second)
    }

    /// Breadth-first order of the faces of `set` reachable from `from`.
    fn flood(&mut self, set: &[u32], from: &[u32]) -> Vec<u32> {
        let stamp = self.mark_set(set);
        self.stamp += 1;
        let seen = self.stamp;
        let mut order = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        for &f in from {
            self.mark[f as usize] = seen;
            queue.push_back(f);
        }
        while let Some(f) = queue.pop_front() {
            order.push(f);
            for he in f as usize * 3..f as usize * 3 + 3 {
                if let Some(g) = self.across(he) {
                    if self.mark[g] == stamp {
                        self.mark[g] = seen;
                        queue.push_back(g as u32);
                    }
                }
            }
        }
        order
    }
}

struct Segment {
    a: [f64; 2],
    b: [f64; 2],
    /// Welded end points: segments sharing one never count as crossing.
    ends: [u32; 2],
}

/// Whether any two segments that share no end point properly cross, found
/// through a uniform grid over their bounds.
fn segments_cross(segs: &[Segment]) -> bool {
    if segs.len() < 2 {
        return false;
    }
    let mut lo = [f64::MAX; 2];
    let mut hi = [f64::MIN; 2];
    for s in segs {
        for p in [s.a, s.b] {
            for c in 0..2 {
                lo[c] = lo[c].min(p[c]);
                hi[c] = hi[c].max(p[c]);
            }
        }
    }
    let size = [(hi[0] - lo[0]).max(1e-30), (hi[1] - lo[1]).max(1e-30)];
    let side = (segs.len() as f64).sqrt().ceil().max(1.0) as usize;
    let cell = |v: f64, c: usize| (((v - lo[c]) / size[c] * side as f64) as usize).min(side - 1);
    let mut grid: Vec<Vec<u32>> = vec![Vec::new(); side * side];
    for (i, s) in segs.iter().enumerate() {
        let (x0, x1) = (cell(s.a[0].min(s.b[0]), 0), cell(s.a[0].max(s.b[0]), 0));
        let (y0, y1) = (cell(s.a[1].min(s.b[1]), 1), cell(s.a[1].max(s.b[1]), 1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                grid[y * side + x].push(i as u32);
            }
        }
    }
    let scale = size[0].max(size[1]);
    let eps = scale * scale * 1e-12;
    for list in &grid {
        for (k, &i) in list.iter().enumerate() {
            for &j in &list[k + 1..] {
                let (s, t) = (&segs[i as usize], &segs[j as usize]);
                if s.ends.iter().any(|e| t.ends.contains(e)) {
                    continue;
                }
                if cross_properly(s.a, s.b, t.a, t.b, eps) {
                    return true;
                }
            }
        }
    }
    false
}

fn cross_properly(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], eps: f64) -> bool {
    let orient = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let opposite = |x: f64, y: f64| (x > eps && y < -eps) || (x < -eps && y > eps);
    opposite(orient(a, b, c), orient(a, b, d)) && opposite(orient(c, d, a), orient(c, d, b))
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[cfg(test)]
mod tests {
    use super::super::mesh::{default_tolerance, topology};
    use super::*;

    fn torus(nu: u32, nv: u32) -> (Vec<[f32; 3]>, Vec<u32>) {
        let tau = std::f32::consts::TAU;
        let mut p = Vec::new();
        for i in 0..nu {
            let u = i as f32 / nu as f32 * tau;
            for j in 0..nv {
                let v = j as f32 / nv as f32 * tau;
                let r = 1.0 + 0.4 * v.cos();
                p.push([r * u.cos(), r * u.sin(), 0.4 * v.sin()]);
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
        (p, idx)
    }

    /// A helical strip of two turns, which overlaps itself seen down its axis.
    fn spiral() -> (Vec<[f32; 3]>, Vec<u32>) {
        let tau = std::f32::consts::TAU;
        let steps = 128u32;
        let mut p = Vec::new();
        for s in 0..=steps {
            let a = s as f32 / 64.0 * tau;
            for r in [0.5f32, 1.5] {
                p.push([r * a.cos(), r * a.sin(), s as f32 / 64.0 * 0.3]);
            }
        }
        let mut idx = Vec::new();
        for s in 0..steps {
            let a = s * 2;
            idx.extend_from_slice(&[a, a + 1, a + 3, a, a + 3, a + 2]);
        }
        (p, idx)
    }

    fn check(p: &[[f32; 3]], idx: &[u32]) -> Vec<Vec<u32>> {
        let topo = topology(p, None, idx, default_tolerance(p));
        let charts = charts(p, idx, &topo, 2.0, false);
        let mut seen = vec![0u32; idx.len() / 3];
        for chart in &charts {
            for &f in chart {
                seen[f as usize] += 1;
            }
            let mut s = Segmenter::new(p, idx, &topo, false);
            let reached = s.flood(chart, &chart[..1]);
            assert_eq!(reached.len(), chart.len(), "chart is not connected");
            let normal = s.area_normal(chart);
            assert!(
                chart
                    .iter()
                    .all(|&f| dot(topo.face_normal[f as usize], normal) > 0.0)
            );
            assert!(
                !s.boundary_crosses(chart, normal),
                "chart folds over itself"
            );
        }
        assert!(
            seen.iter().all(|&n| n == 1),
            "every face in exactly one chart"
        );
        charts
    }

    #[test]
    fn torus_charts_cover_every_face_once() {
        let (p, idx) = torus(48, 24);
        let charts = check(&p, &idx);
        assert!(
            charts.len() > 4 && charts.len() < 40,
            "{} charts",
            charts.len()
        );
    }

    #[test]
    fn a_spiral_is_split_where_it_would_overlap() {
        let (p, idx) = spiral();
        let charts = check(&p, &idx);
        assert!(charts.len() >= 2, "two turns cannot project as one chart");
    }
}
