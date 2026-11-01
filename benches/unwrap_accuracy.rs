//! How accurately a lightmap baked on the unwrap reproduces the lighting, per
//! mesh of the unwrap test set, on a GPU.
//!
//! Each mesh is scaled to a common size and lit in a small scene (a floor, a
//! red wall for colour bleed, a floating box casting a shadow, a sky and a
//! directional key). Ground truth does not depend on any unwrap: points are
//! scattered over the surface by area and traced directly at `--reference`
//! samples (default 16384). The mesh is then unwrapped at a fixed density
//! (`--texels`, default 65536 texels of surface), baked through the texel
//! G-buffer, the GI trace and the crate's cleanup (denoise, stitch, dilate),
//! and the finished lightmap is read back at the same points with bilinear
//! filtering through each point's UV, the way a renderer samples it.
//!
//! Errors per mesh, against the traced points:
//! - floor: a second trace of the points with another seed, the noise left in
//!   the reference itself; nothing baked can be measured closer than this (at
//!   2048 samples it is as large as the layout error, hence the default);
//! - layout: the bake at the reference sample count with no denoise, so noise
//!   is out of the picture and what is left is the unwrap's own cost (texel
//!   size, seams, uneven density, dilation at chart edges);
//! - each count in `--counts` (default 16,64), denoised as a bake would be.
//!
//! Errors are RMSE relative to the reference irradiance, the mean difference in
//! 8-bit display code values after a Reinhard tonemap and gamma 2.2 (about 1
//! is the smallest visible step), and the 99th percentile of that, which is
//! where seams and leaks show.
//!
//! Run (needs a GPU):
//!   cargo bench --features gpu-bench --bench unwrap_accuracy
//!   cargo bench --features gpu-bench --bench unwrap_accuracy -- --reference 2048   # quick
//!   cargo bench --features gpu-bench --bench unwrap_accuracy -- --only torus --counts 64

#[path = "../tests/support/fixture.rs"]
mod fixture;
#[path = "../tests/support/unwrap_check.rs"]
mod unwrap_check;

use glam::{Mat3, Mat4, Vec3};
use viewport_lib::bake::{TexelGeometry, rasterize_texel_gbuffer};
use viewport_lib::raytrace::{RtLight, RtMaterial, RtScene, RtSettings, TexelSurfaces, Tracer};
use viewport_lib::{Colour, gpu, primitives};
use viewport_lib_lightbake::denoise::{DenoiseParams, denoise, dilate};
use viewport_lib_lightbake::stitch::{StitchGeometry, StitchParams, stitch};
use viewport_lib_lightbake::{UnwrapInput, UnwrapOptions, UnwrapResult, unwrap};

const PADDING: u32 = 4;
const LIGHT_DIR: Vec3 = Vec3::new(0.4, -0.32, 1.0);

struct Args {
    reference: u32,
    counts: Vec<u32>,
    texels: f32,
    points: usize,
    only: Option<String>,
}

fn args() -> Args {
    let mut a = Args {
        reference: 16384,
        counts: vec![16, 64],
        texels: 65536.0,
        points: 40_000,
        only: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--reference" => {
                a.reference = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .expect("--reference N")
            }
            "--counts" => {
                a.counts = it
                    .next()
                    .map(|v| v.split(',').filter_map(|n| n.parse().ok()).collect())
                    .expect("--counts 16,64")
            }
            "--texels" => a.texels = it.next().and_then(|v| v.parse().ok()).expect("--texels N"),
            "--points" => a.points = it.next().and_then(|v| v.parse().ok()).expect("--points N"),
            "--only" => a.only = it.next(),
            // `cargo bench` passes `--bench`; ignore it and anything else.
            _ => {}
        }
    }
    a
}

/// A surface point: the triangle it lies on and its barycentric weights.
struct Point {
    tri: usize,
    bary: [f32; 3],
}

/// The mesh placed in the scene: model transform and per-vertex normals (the
/// input's, or smooth ones for a mesh that has none).
struct Placed<'a> {
    case: &'a unwrap_check::Case,
    normals: Vec<[f32; 3]>,
    model: Mat4,
}

fn main() {
    let args = args();
    let Some((device, queue)) = device_queue() else {
        println!("no GPU adapter; skipping");
        return;
    };
    println!(
        "unwrap accuracy: reference {} samples, {} points per mesh, {} texels of surface, padding {PADDING}\n",
        args.reference, args.points, args.texels
    );
    print!(
        "{:<15} {:>9} {:>7} {:>6} | {:>21} | {:>21}",
        "mesh", "atlas", "covered", "charts", "floor (rmse code p99)", "layout"
    );
    for n in &args.counts {
        print!(" | {:>21}", format!("{n} spp denoised"));
    }
    println!();

    let mut totals = vec![Totals::default(); 2 + args.counts.len()];
    for case in unwrap_check::cases() {
        if args
            .only
            .as_ref()
            .is_some_and(|o| !case.name.contains(o.as_str()))
        {
            continue;
        }
        let placed = place(&case);
        let scene = build_scene(&placed);
        let mut tracer = Tracer::new(&device, &queue, &scene);
        let points = scatter(&case, args.points, 17);
        let mut trace = |seed| {
            trace_points(
                &device,
                &queue,
                &mut tracer,
                &placed,
                &points,
                args.reference,
                seed,
            )
        };
        let truth = trace(7919);
        let floor = Err::of_points(&trace(4049), &truth);

        let tpu = (args.texels / case.area().max(1e-12)).sqrt();
        let opts = UnwrapOptions {
            texels_per_unit: tpu,
            padding: PADDING,
            ..Default::default()
        };
        let input = UnwrapInput {
            positions: &case.positions,
            normals: Some(&placed.normals),
            indices: &case.indices,
        };
        let un = unwrap(&input, &opts).expect("unwrap");
        let row = measure(
            &device,
            &queue,
            &mut tracer,
            &placed,
            &un,
            &points,
            &truth,
            &args,
        );
        print!(
            "{:<15} {:>9} {:>7} {:>6}",
            case.name,
            format!("{}x{}", un.width, un.height),
            row.covered,
            un.chart_count
        );
        print!(" | {}", floor.cell());
        totals[0].add(&floor);
        for (k, e) in row.errors.iter().enumerate() {
            print!(" | {}", e.cell());
            totals[k + 1].add(e);
        }
        println!();
    }
    print!("{:<15} {:>9} {:>7} {:>6}", "mean", "", "", "");
    for t in &totals {
        print!(" | {}", t.cell());
    }
    println!(
        "\n\nrmse: relative to the traced reference; code: mean |difference| in 8-bit display values; \
         p99: 99th percentile of that. floor: the reference traced twice. layout: reference samples, no denoise."
    );
}

/// Centre the mesh, scale it to a 2-unit radius and stand it 0.3 above the
/// floor.
fn place(case: &unwrap_check::Case) -> Placed<'_> {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for p in &case.positions {
        lo = lo.min(Vec3::from_array(*p));
        hi = hi.max(Vec3::from_array(*p));
    }
    let centre = (lo + hi) * 0.5;
    let radius = ((hi - lo) * 0.5).length().max(1e-6);
    let s = 2.0 / radius;
    let lift = (centre.z - lo.z) * s + 0.3;
    let model = Mat4::from_translation(Vec3::new(0.0, 0.0, lift))
        * Mat4::from_scale(Vec3::splat(s))
        * Mat4::from_translation(-centre);
    let normals = case
        .normals
        .clone()
        .unwrap_or_else(|| smooth_normals(&case.positions, &case.indices));
    Placed {
        case,
        normals,
        model,
    }
}

fn build_scene(p: &Placed) -> RtScene {
    let mut scene = RtScene::new();
    scene.set_sky([0.16, 0.18, 0.24], [0.03, 0.03, 0.04]);
    let mut add = |pos: &[[f32; 3]], nrm: &[[f32; 3]], idx: &[u32], xf: Mat4, colour: [f32; 3]| {
        let nm = Mat3::from_mat4(xf);
        let wp: Vec<Vec3> = pos
            .iter()
            .map(|v| xf.transform_point3(Vec3::from_array(*v)))
            .collect();
        let wn: Vec<Vec3> = nrm
            .iter()
            .map(|n| (nm * Vec3::from_array(*n)).normalize_or_zero())
            .collect();
        scene.add_mesh(
            &wp,
            idx,
            Some(&wn),
            RtMaterial {
                base_colour: Colour::from_linear_rgb_array(colour),
                roughness: 0.9,
                ..RtMaterial::default()
            },
        );
    };
    add(
        &p.case.positions,
        &p.normals,
        &p.case.indices,
        p.model,
        [0.8, 0.8, 0.8],
    );
    let floor = primitives::plane(16.0, 16.0);
    add(
        &floor.positions,
        &floor.normals,
        &floor.indices,
        Mat4::IDENTITY,
        [0.75, 0.75, 0.75],
    );
    let wall = primitives::plane(16.0, 8.0);
    add(
        &wall.positions,
        &wall.normals,
        &wall.indices,
        Mat4::from_translation(Vec3::new(-3.5, 0.0, 4.0))
            * Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2),
        [0.85, 0.12, 0.10],
    );
    let block = primitives::cuboid(1.2, 1.2, 1.2);
    add(
        &block.positions,
        &block.normals,
        &block.indices,
        Mat4::from_translation(Vec3::new(1.8, 1.2, 5.5)),
        [0.6, 0.6, 0.6],
    );
    scene.add_light(RtLight::Directional {
        direction: LIGHT_DIR.normalize().to_array(),
        colour: Colour::linear_rgb(2.1, 2.05, 1.9),
    });
    scene
}

/// About `count` points spread over the surface in proportion to area, at
/// uniformly random barycentric positions, from a fixed seed.
fn scatter(case: &unwrap_check::Case, count: usize, seed: u64) -> Vec<Point> {
    let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 40) as f32 / (1u64 << 24) as f32
    };
    let areas: Vec<f32> = case
        .indices
        .chunks_exact(3)
        .map(|t| {
            let p = |k: usize| Vec3::from_array(case.positions[t[k] as usize]);
            0.5 * (p(1) - p(0)).cross(p(2) - p(0)).length()
        })
        .collect();
    let total: f32 = areas.iter().sum();
    let mut out = Vec::with_capacity(count);
    for (tri, a) in areas.iter().enumerate() {
        let want = a / total * count as f32;
        let n = want.floor() as usize + usize::from(next() < want.fract());
        for _ in 0..n {
            let (r1, r2) = (next().sqrt(), next());
            out.push(Point {
                tri,
                bary: [1.0 - r1, r1 * (1.0 - r2), r1 * r2],
            });
        }
    }
    out
}

/// Trace every point directly. Returns irradiance per point.
fn trace_points(
    device: &gpu::Device,
    queue: &gpu::Queue,
    tracer: &mut Tracer,
    p: &Placed,
    points: &[Point],
    samples: u32,
    seed: u32,
) -> Vec<[f32; 3]> {
    let width = 256u32;
    let height = (points.len() as u32).div_ceil(width).max(1);
    let n = (width * height) as usize;
    let mut world_pos = vec![[0.0f32; 4]; n];
    let mut world_normal = vec![[0.0f32; 4]; n];
    let nm = Mat3::from_mat4(p.model);
    for (k, pt) in points.iter().enumerate() {
        let t = &p.case.indices[pt.tri * 3..pt.tri * 3 + 3];
        let mut pos = Vec3::ZERO;
        let mut nrm = Vec3::ZERO;
        for c in 0..3 {
            pos += Vec3::from_array(p.case.positions[t[c] as usize]) * pt.bary[c];
            nrm += Vec3::from_array(p.normals[t[c] as usize]) * pt.bary[c];
        }
        let wp = p.model.transform_point3(pos);
        let wn = (nm * nrm).normalize_or_zero();
        world_pos[k] = [wp.x, wp.y, wp.z, 1.0];
        world_normal[k] = [wn.x, wn.y, wn.z, 0.0];
    }
    let bake = tracer.bake_directional(
        device,
        queue,
        &TexelSurfaces {
            width,
            height,
            world_pos: &world_pos,
            world_normal: &world_normal,
        },
        &RtSettings {
            samples,
            max_bounces: 4,
            denoise: false,
            seed,
        },
    );
    (0..points.len())
        .map(|k| {
            let i = k * 4;
            [
                bake.irradiance[i],
                bake.irradiance[i + 1],
                bake.irradiance[i + 2],
            ]
        })
        .collect()
}

struct Row {
    covered: usize,
    errors: Vec<Err>,
}

/// Bake `un` at the reference count (no denoise) and at each count (denoised),
/// clean each the way a bake does, and measure it at the points.
#[allow(clippy::too_many_arguments)]
fn measure(
    device: &gpu::Device,
    queue: &gpu::Queue,
    tracer: &mut Tracer,
    p: &Placed,
    un: &UnwrapResult,
    points: &[Point],
    truth: &[[f32; 3]],
    args: &Args,
) -> Row {
    let (w, h) = (un.width, un.height);
    let gbuf = rasterize_texel_gbuffer(
        device,
        queue,
        &TexelGeometry {
            positions: &un.positions,
            normals: &un.normals,
            uv1: &un.uv1,
            indices: &un.indices,
            model: p.model,
        },
        w,
        h,
    );
    let covered = gbuf.world_pos.iter().filter(|q| q[3] > 0.5).count();
    let trace = |tracer: &mut Tracer, samples: u32, seed: u32| -> Vec<[f32; 4]> {
        let bake = tracer.bake_directional(
            device,
            queue,
            &TexelSurfaces {
                width: w,
                height: h,
                world_pos: &gbuf.world_pos,
                world_normal: &gbuf.world_normal,
            },
            &RtSettings {
                samples,
                max_bounces: 4,
                denoise: false,
                seed,
            },
        );
        bake.irradiance
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect()
    };
    let clean = |raw: &[[f32; 4]], do_denoise: bool| {
        let d = if do_denoise {
            denoise(
                raw,
                &gbuf.world_pos,
                &gbuf.world_normal,
                w,
                h,
                &DenoiseParams::default(),
            )
        } else {
            raw.to_vec()
        };
        let s = stitch(
            &d,
            w,
            h,
            &StitchGeometry {
                positions: &un.positions,
                uv1: &un.uv1,
                indices: &un.indices,
                normals: Some(&un.normals),
            },
            &StitchParams::default(),
        );
        dilate(&s, w, h, PADDING)
    };
    let mut errors = Vec::new();
    let layout = clean(&trace(tracer, args.reference, 1), false);
    errors.push(Err::of(&layout, w, h, un, points, truth));
    for &n in &args.counts {
        let atlas = clean(&trace(tracer, n, 1), true);
        errors.push(Err::of(&atlas, w, h, un, points, truth));
    }
    Row { covered, errors }
}

/// Error of a cleaned atlas read back at the points.
#[derive(Default, Clone)]
struct Err {
    sq: f64,
    ref_sq: f64,
    codes: Vec<f32>,
}

impl Err {
    fn of(
        atlas: &[[f32; 4]],
        w: u32,
        h: u32,
        un: &UnwrapResult,
        points: &[Point],
        truth: &[[f32; 3]],
    ) -> Err {
        let mut e = Err::default();
        for (pt, t) in points.iter().zip(truth) {
            let corners = &un.indices[pt.tri * 3..pt.tri * 3 + 3];
            let mut uv = [0.0f32; 2];
            for c in 0..3 {
                let u = un.uv1[corners[c] as usize];
                uv[0] += u[0] * pt.bary[c];
                uv[1] += u[1] * pt.bary[c];
            }
            let got = bilinear(atlas, w, h, uv);
            for c in 0..3 {
                let d = f64::from(got[c] - t[c]);
                e.sq += d * d;
                e.ref_sq += f64::from(t[c]) * f64::from(t[c]);
                e.codes.push((code(got[c]) - code(t[c])).abs());
            }
        }
        e
    }

    fn of_points(got: &[[f32; 3]], truth: &[[f32; 3]]) -> Err {
        let mut e = Err::default();
        for (g, t) in got.iter().zip(truth) {
            for c in 0..3 {
                let d = f64::from(g[c] - t[c]);
                e.sq += d * d;
                e.ref_sq += f64::from(t[c]) * f64::from(t[c]);
                e.codes.push((code(g[c]) - code(t[c])).abs());
            }
        }
        e
    }

    fn rmse(&self) -> f64 {
        (self.sq / self.ref_sq.max(1e-30)).sqrt()
    }

    fn cell(&self) -> String {
        let mut c = self.codes.clone();
        let mean = c.iter().map(|&v| f64::from(v)).sum::<f64>() / c.len().max(1) as f64;
        format!(
            "{:>6.2}% {:>5.2} {:>6.1}",
            100.0 * self.rmse(),
            mean,
            percentile(&mut c, 0.99)
        )
    }
}

/// Mean of the per-mesh errors.
#[derive(Default, Clone)]
struct Totals {
    rmse: f64,
    code: f64,
    p99: f64,
    n: u32,
}

impl Totals {
    fn add(&mut self, e: &Err) {
        let mut c = e.codes.clone();
        self.rmse += e.rmse();
        self.code += c.iter().map(|&v| f64::from(v)).sum::<f64>() / c.len().max(1) as f64;
        self.p99 += f64::from(percentile(&mut c, 0.99));
        self.n += 1;
    }

    fn cell(&self) -> String {
        let n = f64::from(self.n.max(1));
        format!(
            "{:>6.2}% {:>5.2} {:>6.1}",
            100.0 * self.rmse / n,
            self.code / n,
            self.p99 / n
        )
    }
}

/// Bilinear read of an RGBA atlas at a `[0, 1]` UV, texel centres at half
/// integers, clamped at the edges.
fn bilinear(atlas: &[[f32; 4]], w: u32, h: u32, uv: [f32; 2]) -> [f32; 3] {
    let x = uv[0] * w as f32 - 0.5;
    let y = uv[1] * h as f32 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |xi: f32, yi: f32| {
        let xi = (xi as i64).clamp(0, w as i64 - 1) as usize;
        let yi = (yi as i64).clamp(0, h as i64 - 1) as usize;
        atlas[yi * w as usize + xi]
    };
    let (a, b, c, d) = (
        at(x0, y0),
        at(x0 + 1.0, y0),
        at(x0, y0 + 1.0),
        at(x0 + 1.0, y0 + 1.0),
    );
    let mut out = [0.0; 3];
    for k in 0..3 {
        let top = a[k] * (1.0 - fx) + b[k] * fx;
        let bottom = c[k] * (1.0 - fx) + d[k] * fx;
        out[k] = top * (1.0 - fy) + bottom * fy;
    }
    out
}

/// Displayed value in 8-bit codes: radiance `E / pi`, Reinhard, gamma 2.2.
fn code(v: f32) -> f32 {
    let v = (v / std::f32::consts::PI).max(0.0);
    255.0 * (v / (1.0 + v)).powf(1.0 / 2.2)
}

fn percentile(v: &mut [f32], q: f64) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let k = ((v.len() - 1) as f64 * q).round() as usize;
    *v.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
}

fn smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for t in indices.chunks_exact(3) {
        let p = |k: usize| Vec3::from_array(positions[t[k] as usize]);
        let n = (p(1) - p(0)).cross(p(2) - p(0));
        for &k in t {
            acc[k as usize] += n;
        }
    }
    acc.iter()
        .map(|n| n.try_normalize().unwrap_or(Vec3::Z).to_array())
        .collect()
}

fn device_queue() -> Option<(gpu::Device, gpu::Queue)> {
    let instance = gpu::default_instance();
    let adapter = pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions {
        power_preference: gpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .ok()?;
    pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).ok()
}
