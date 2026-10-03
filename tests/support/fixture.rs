//! A CPU stand-in for a real bake, shared by the tests and the benches.
//!
//! The real texel G-buffer and GI solve run on the GPU in viewport-lib. This
//! module replaces both with CPU versions that produce the same shape of data,
//! so the CPU stages can be measured and tested at realistic sizes without a
//! device:
//!
//! - [`rasterise`] fills a texel G-buffer (world position with coverage in `w`,
//!   world normal) by rasterising the unwrapped mesh in UV space.
//! - [`synthetic_gi`] turns a G-buffer into a noisy irradiance atlas: smooth
//!   shading from a directional light, a per-chart gain so the two sides of every
//!   seam disagree, and per-texel noise like an undersampled path trace.
//! - [`CpuPasses`] wraps both as a [`SceneBakePasses`] and times them, so the
//!   scene orchestrator's own CPU cost is its wall time minus the pass time.
//! - [`PolledPasses`] wraps them as a [`SceneBakeJobPasses`] whose results
//!   only arrive after a few polls, like a GPU pass in flight.
//!
//! [`scene_objects`] mirrors the meshes the viewport-lib showcase bakes;
//! [`props`] builds a level-sized scene of many small objects.

#![allow(dead_code)]

use std::time::{Duration, Instant};
use viewport_lib_lightbake::{
    BakeGeometry, GiBake, SceneBakeJobPasses, SceneBakePasses, TexelGbuffer, UnwrapInput,
    UnwrapOptions, UnwrapResult, unwrap,
};

/// An indexed triangle mesh with per-vertex normals.
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

/// A mesh to bake and where it sits in the world.
pub struct Object {
    pub name: &'static str,
    pub mesh: Mesh,
    /// World transform, column-major.
    pub model: [[f32; 4]; 4],
}

/// The baked objects of the viewport-lib showcase's lightmap page: a floor, a
/// torus, an icosphere, a cuboid and a finely tessellated torus, at the same
/// sizes and placements.
pub fn scene_objects() -> Vec<Object> {
    vec![
        Object {
            name: "floor",
            mesh: grid_plane(20.0, 14.0, 8),
            model: IDENTITY,
        },
        Object {
            name: "torus",
            mesh: torus(1.9, 0.7, 64, 32),
            model: mul(translation([0.0, 1.0, 1.1]), rotation_x(0.35)),
        },
        Object {
            name: "icosphere",
            mesh: icosphere(1.5, 4),
            model: translation([-4.6, -1.5, 1.5]),
        },
        Object {
            name: "cuboid",
            mesh: cuboid(2.4, 2.4, 2.4),
            model: mul(translation([4.8, -1.2, 1.2]), rotation_z(0.5)),
        },
        Object {
            name: "fine torus",
            mesh: torus(1.3, 0.5, 96, 48),
            model: mul(translation([0.0, -4.2, 1.35]), rotation_x(1.1)),
        },
    ]
}

/// A level-sized scene: `n` props drawn from four small meshes (a box, an
/// icosphere, a torus and a plane) at seeded random scales from 0.3 to about 6
/// units, mostly small, spread over a 100 x 100 area; then `big` 100 x 100
/// planes, the kind of object (terrain, a building floor) that outgrows an atlas
/// page at game texel densities.
pub fn props(n: usize, big: usize, seed: u64) -> Vec<Object> {
    let library = [
        ("box", cuboid(1.0, 1.0, 1.0)),
        ("icosphere", icosphere(0.5, 2)),
        ("torus", torus(0.5, 0.2, 24, 12)),
        ("plane", grid_plane(1.0, 1.0, 4)),
    ];
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n + big);
    for i in 0..n {
        let (name, m) = &library[i % library.len()];
        let k = 0.3 + rng.next() * rng.next() * 6.0;
        out.push(Object {
            name: *name,
            mesh: Mesh {
                positions: m
                    .positions
                    .iter()
                    .map(|p| [p[0] * k, p[1] * k, p[2] * k])
                    .collect(),
                normals: m.normals.clone(),
                indices: m.indices.clone(),
            },
            model: translation([rng.next() * 100.0, rng.next() * 100.0, 0.0]),
        });
    }
    for i in 0..big {
        out.push(Object {
            name: "big plane",
            mesh: grid_plane(100.0, 100.0, 16),
            model: translation([50.0, 50.0, -0.1 - i as f32]),
        });
    }
    out
}

/// Unwrap a mesh the way the showcase does: a fixed resolution and a 6-texel
/// gutter, density left to xatlas.
pub fn unwrap_mesh(mesh: &Mesh, resolution: u32) -> UnwrapResult {
    unwrap(
        &UnwrapInput {
            positions: &mesh.positions,
            normals: Some(&mesh.normals),
            indices: &mesh.indices,
        },
        &UnwrapOptions {
            resolution,
            padding: 6,
            ..Default::default()
        },
    )
    .expect("unwrap")
}

/// Rasterise an unwrapped mesh into its atlas: every texel whose centre falls
/// inside a triangle gets the interpolated world position (`w` = 1) and world
/// normal. Uncovered texels stay zero.
pub fn rasterise(geom: &BakeGeometry<'_>, width: u32, height: u32) -> TexelGbuffer {
    let n = (width * height) as usize;
    let mut world_pos = vec![[0.0f32; 4]; n];
    let mut world_normal = vec![[0.0f32; 4]; n];
    let (fw, fh) = (width as f32, height as f32);
    for tri in geom.indices.chunks_exact(3) {
        let t = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let uv = t.map(|i| [geom.uv1[i][0] * fw, geom.uv1[i][1] * fh]);
        let area = (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1])
            - (uv[2][0] - uv[0][0]) * (uv[1][1] - uv[0][1]);
        if area.abs() < 1e-12 {
            continue;
        }
        let lo_x = uv.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
        let hi_x = uv.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
        let lo_y = uv.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let hi_y = uv.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
        let x0 = (lo_x.floor() as i64).max(0);
        let x1 = (hi_x.ceil() as i64).min(width as i64 - 1);
        let y0 = (lo_y.floor() as i64).max(0);
        let y1 = (hi_y.ceil() as i64).min(height as i64 - 1);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let edge = |a: [f32; 2], b: [f32; 2]| {
                    ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / area
                };
                let l = [edge(uv[1], uv[2]), edge(uv[2], uv[0]), edge(uv[0], uv[1])];
                if l.iter().any(|&v| v < -1e-6) {
                    continue;
                }
                let lerp = |a: &[[f32; 3]]| {
                    let mut o = [0.0f32; 3];
                    for (k, &i) in t.iter().enumerate() {
                        for c in 0..3 {
                            o[c] += l[k] * a[i][c];
                        }
                    }
                    o
                };
                let p = transform_point(&geom.model, lerp(geom.positions));
                let nn = normalise(transform_vector(&geom.model, lerp(geom.normals)));
                let i = y as usize * width as usize + x as usize;
                world_pos[i] = [p[0], p[1], p[2], 1.0];
                world_normal[i] = [nn[0], nn[1], nn[2], 0.0];
            }
        }
    }
    TexelGbuffer {
        width,
        height,
        world_pos,
        world_normal,
    }
}

/// A noisy irradiance atlas for a G-buffer, flattened RGBA with coverage in `w`.
///
/// Shading is a directional light plus a dim sky, modulated by a smooth spatial
/// pattern. Each chart (connected run of covered texels) gets its own gain of up
/// to +-10%, so every seam has a step for the stitch to remove, and each texel
/// gets up to +-15% noise for the denoiser. Deterministic for a given `seed`.
pub fn synthetic_gi(gbuf: &TexelGbuffer, seed: u64) -> GiBake {
    let (w, h) = (gbuf.width as usize, gbuf.height as usize);
    let n = w * h;
    let covered = |i: usize| gbuf.world_pos[i][3] != 0.0;
    let mut rng = Rng::new(seed);

    // Charts are the connected components of coverage (the unwrap leaves a
    // gutter between them).
    let mut chart = vec![u32::MAX; n];
    let mut gains = Vec::new();
    let mut stack = Vec::new();
    for s in 0..n {
        if !covered(s) || chart[s] != u32::MAX {
            continue;
        }
        let id = gains.len() as u32;
        gains.push(1.0 + (rng.next() - 0.5) * 0.2);
        chart[s] = id;
        stack.push(s);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if covered(j) && chart[j] == u32::MAX {
                    chart[j] = id;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
    }

    let light = normalise([0.4, -0.32, 1.0]);
    let tint = [2.1, 2.05, 1.9];
    let mut irradiance = vec![0.0f32; n * 4];
    for i in 0..n {
        if !covered(i) {
            continue;
        }
        let p = gbuf.world_pos[i];
        let nn = gbuf.world_normal[i];
        let ndl = (nn[0] * light[0] + nn[1] * light[1] + nn[2] * light[2]).max(0.0);
        let pattern = 0.6 + 0.4 * (1.3 * p[0]).sin() * (1.1 * p[1]).cos();
        let g = gains[chart[i] as usize];
        for c in 0..3 {
            let e = (0.3 + tint[c] * ndl * pattern) * g;
            irradiance[i * 4 + c] = e * (1.0 + (rng.next() - 0.5) * 0.3);
        }
        irradiance[i * 4 + 3] = 1.0;
    }
    GiBake { irradiance }
}

/// [`SceneBakePasses`] backed by [`rasterise`] and [`synthetic_gi`], timing
/// itself so a caller can subtract the stand-in passes from a bake's wall time.
pub struct CpuPasses {
    seed: u64,
    /// Time spent inside the two passes so far.
    pub pass_time: Duration,
}

impl CpuPasses {
    pub fn new(seed: u64) -> Self {
        CpuPasses {
            seed,
            pass_time: Duration::ZERO,
        }
    }
}

impl SceneBakePasses for CpuPasses {
    fn texel_gbuffer(&mut self, geom: &BakeGeometry<'_>, width: u32, height: u32) -> TexelGbuffer {
        let t = Instant::now();
        let g = rasterise(geom, width, height);
        self.pass_time += t.elapsed();
        g
    }

    fn solve_gi(&mut self, gbuffer: &TexelGbuffer) -> GiBake {
        let t = Instant::now();
        self.seed = self.seed.wrapping_add(1);
        let g = synthetic_gi(gbuffer, self.seed);
        self.pass_time += t.elapsed();
        g
    }
}

/// [`SceneBakeJobPasses`] over [`CpuPasses`]: each pass runs when it is started,
/// but its result is only handed over on the `latency`-th poll, so a
/// [`viewport_lib_lightbake::SceneBakeJob`] sees passes in flight the way it
/// does against a GPU.
pub struct PolledPasses {
    pub inner: CpuPasses,
    latency: u32,
    polls: u32,
    gbuffer: Option<TexelGbuffer>,
    gi: Option<GiBake>,
}

impl PolledPasses {
    pub fn new(seed: u64, latency: u32) -> Self {
        PolledPasses {
            inner: CpuPasses::new(seed),
            latency: latency.max(1),
            polls: 0,
            gbuffer: None,
            gi: None,
        }
    }

    fn ready(&mut self) -> bool {
        self.polls += 1;
        self.polls >= self.latency
    }
}

impl SceneBakeJobPasses for PolledPasses {
    fn start_texel_gbuffer(&mut self, geom: &BakeGeometry<'_>, width: u32, height: u32) {
        self.polls = 0;
        self.gbuffer = Some(self.inner.texel_gbuffer(geom, width, height));
    }

    fn poll_texel_gbuffer(&mut self) -> Option<TexelGbuffer> {
        if self.ready() {
            self.gbuffer.take()
        } else {
            None
        }
    }

    fn start_solve_gi(&mut self, gbuffer: &TexelGbuffer) {
        self.polls = 0;
        self.gi = Some(self.inner.solve_gi(gbuffer));
    }

    fn poll_solve_gi(&mut self) -> Option<GiBake> {
        if self.ready() { self.gi.take() } else { None }
    }
}

/// Reinterpret a flattened RGBA slice as `[f32; 4]` texels.
pub fn to_rgba4(rgba: &[f32]) -> Vec<[f32; 4]> {
    rgba.chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect()
}

/// Largest per-channel difference between two atlases over the texels covered
/// in `a`.
pub fn max_diff(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    a.iter()
        .zip(b)
        .filter(|(p, _)| p[3] > 0.5)
        .map(|(p, q)| (0..3).map(|c| (p[c] - q[c]).abs()).fold(0.0, f32::max))
        .fold(0.0, f32::max)
}

// ---- meshes ----

/// A flat plane on z = 0, `sx` by `sy`, centred, facing +Z, `n` cells a side.
pub fn grid_plane(sx: f32, sy: f32, n: u32) -> Mesh {
    let verts = n + 1;
    let mut positions = Vec::new();
    for j in 0..verts {
        for i in 0..verts {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            positions.push([(u - 0.5) * sx, (v - 0.5) * sy, 0.0]);
        }
    }
    let mut indices = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = j * verts + i;
            let (b, c) = (a + 1, a + verts);
            indices.extend_from_slice(&[a, b, c + 1, a, c + 1, c]);
        }
    }
    let normals = vec![[0.0, 0.0, 1.0]; positions.len()];
    Mesh {
        positions,
        normals,
        indices,
    }
}

/// A torus around +Z: tube radius `minor` swept at radius `major`, `nu` segments
/// around the ring and `nv` around the tube. Closed, so the seam where the
/// parameterisation wraps is shared vertices, not a cut.
pub fn torus(major: f32, minor: f32, nu: u32, nv: u32) -> Mesh {
    let tau = std::f32::consts::TAU;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for i in 0..nu {
        let u = i as f32 / nu as f32 * tau;
        for j in 0..nv {
            let v = j as f32 / nv as f32 * tau;
            let r = major + minor * v.cos();
            positions.push([r * u.cos(), r * u.sin(), minor * v.sin()]);
            normals.push([v.cos() * u.cos(), v.cos() * u.sin(), v.sin()]);
        }
    }
    let mut indices = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let at = |a: u32, b: u32| (a % nu) * nv + (b % nv);
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    Mesh {
        positions,
        normals,
        indices,
    }
}

/// An icosphere of `radius`, the icosahedron split `subdiv` times.
pub fn icosphere(radius: f32, subdiv: u32) -> Mesh {
    let t = (1.0 + 5.0f32.sqrt()) / 2.0;
    let mut dirs: Vec<[f32; 3]> = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ]
    .iter()
    .map(|&p| normalise(p))
    .collect();
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdiv {
        let mut mid = std::collections::HashMap::new();
        let mut midpoint = |a: u32, b: u32, dirs: &mut Vec<[f32; 3]>| {
            *mid.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (p, q) = (dirs[a as usize], dirs[b as usize]);
                dirs.push(normalise([p[0] + q[0], p[1] + q[1], p[2] + q[2]]));
                dirs.len() as u32 - 1
            })
        };
        let mut next = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let ab = midpoint(a, b, &mut dirs);
            let bc = midpoint(b, c, &mut dirs);
            let ca = midpoint(c, a, &mut dirs);
            next.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = next;
    }
    Mesh {
        positions: dirs
            .iter()
            .map(|d| [d[0] * radius, d[1] * radius, d[2] * radius])
            .collect(),
        normals: dirs,
        indices: faces.into_iter().flatten().collect(),
    }
}

/// An axis-aligned box centred at the origin, with split vertices so every face
/// keeps its own flat normal.
pub fn cuboid(sx: f32, sy: f32, sz: f32) -> Mesh {
    let h = [sx * 0.5, sy * 0.5, sz * 0.5];
    // (normal, two in-face axes) per face, chosen so the winding faces outward.
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for (nrm, a, b) in faces {
        let base = positions.len() as u32;
        for (sa, sb) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let mut p = [0.0f32; 3];
            for c in 0..3 {
                p[c] = (nrm[c] + sa * a[c] + sb * b[c]) * h[c];
            }
            positions.push(p);
            normals.push(nrm);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Mesh {
        positions,
        normals,
        indices,
    }
}

// ---- small maths ----

pub const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub fn translation(t: [f32; 3]) -> [[f32; 4]; 4] {
    let mut m = IDENTITY;
    m[3] = [t[0], t[1], t[2], 1.0];
    m
}

pub fn rotation_x(a: f32) -> [[f32; 4]; 4] {
    let (s, c) = a.sin_cos();
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c, s, 0.0],
        [0.0, -s, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn rotation_z(a: f32) -> [[f32; 4]; 4] {
    let (s, c) = a.sin_cos();
    [
        [c, s, 0.0, 0.0],
        [-s, c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// `a * b` for column-major matrices.
pub fn mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut o = [[0.0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            o[col][row] = (0..4).map(|k| a[k][row] * b[col][k]).sum();
        }
    }
    o
}

fn transform_point(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    let mut o = [m[3][0], m[3][1], m[3][2]];
    for c in 0..3 {
        for r in 0..3 {
            o[r] += m[c][r] * p[c];
        }
    }
    o
}

/// The upper 3x3 applied to a direction. Exact for normals under the rigid
/// transforms used here.
fn transform_vector(m: &[[f32; 4]; 4], v: [f32; 3]) -> [f32; 3] {
    let mut o = [0.0f32; 3];
    for c in 0..3 {
        for r in 0..3 {
            o[r] += m[c][r] * v[c];
        }
    }
    o
}

fn normalise(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 0.0 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        v
    }
}

/// Xorshift: deterministic noise without a dependency.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    /// Uniform in `[0, 1)`.
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}
