//! The viewport-lib showcase's lightmap bake, headless, with a full timing
//! breakdown.
//!
//! Rebuilds the showcase's room (floor, torus, icosphere, normal-mapped cuboid,
//! multi-page fine torus, coloured walls, directional key) and runs its bake the
//! same way: the cuboid and the multi-page torus go through the per-piece path
//! (texel G-buffer and GI per page, then denoise, a stacked cross-page stitch,
//! dilate and directional encode), and the floor, torus and icosphere go through
//! one `bake_scene_prepared` call. Nothing is uploaded or drawn.
//!
//! Every GPU pass and every CPU stage is timed. The scene orchestrator's CPU work
//! is its wall time minus the passes it called, and the GI and G-buffer it was
//! handed are kept so its stages can be re-run and timed one by one, with the
//! same parameters it uses. Each stitch reports its solve size and convergence.
//!
//! With `--quality`, it instead measures how far a bake at a given sample count
//! is from a high-sample reference, with and without the denoiser, so the
//! sample count can be chosen against a number rather than by eye. Every baked
//! piece is traced once at `--reference` samples (default 1024), then at each
//! count in `--counts` (default 8,16,32,64,128); each result is denoised with
//! each pass count in `--passes` (default 0,5; 0 is no denoise), stitched, and
//! compared with the stitched reference over covered texels. Errors are reported as RMSE relative to the reference,
//! and in 8-bit display code values after a Reinhard tonemap and gamma 2.2 (so
//! about 1 is the smallest visible step). `--dump DIR` also writes every piece's
//! atlas for the reference and each setting as a PPM, for a look by eye.
//!
//! Run (needs a GPU):
//!   cargo bench --features gpu-bench --bench showcase
//!   cargo bench --features gpu-bench --bench showcase -- --samples 128 --no-denoise
//!   cargo bench --features gpu-bench --bench showcase -- --quality --passes 0,2,3,4,5

use glam::{Mat3, Mat4, Vec3};
use std::time::{Duration, Instant};
use viewport_lib::bake::{TexelGeometry, rasterize_texel_gbuffer};
use viewport_lib::primitives;
use viewport_lib::raytrace::{RtLight, RtMaterial, RtScene, RtSettings, TexelSurfaces, Tracer};
use viewport_lib::{Colour, MeshData, gpu};
use viewport_lib_lightbake::denoise::{DenoiseParams, denoise, dilate};
use viewport_lib_lightbake::encode::{Encoding, encode, encode_non_directional};
use viewport_lib_lightbake::stitch::{
    StitchGeometry, StitchParams, StitchStats, stitch_with_stats,
};
use viewport_lib_lightbake::{
    BakeControl, BakeGeometry, BakeStage, GiBake, PreparedObject, SceneBakeOptions,
    SceneBakePasses, TexelGbuffer, UnwrapInput, UnwrapOptions, UnwrapResult,
    bake_scene_prepared_with_progress, unwrap_many,
};

/// Requested unwrap resolution, as in the showcase.
const ATLAS: u32 = 512;
const LIGHT_DIR: Vec3 = Vec3::new(0.4, -0.32, 1.0);
const FLOOR_ALBEDO: [f32; 3] = [0.80, 0.80, 0.80];
const TORUS_ALBEDO: [f32; 3] = [0.82, 0.80, 0.72];
const RED: [f32; 3] = [0.85, 0.12, 0.10];
const GREEN: [f32; 3] = [0.15, 0.75, 0.20];
const BACK: [f32; 3] = [0.75, 0.75, 0.78];
const SPHERE_ALBEDO: [f32; 3] = [0.78, 0.80, 0.85];
const BOX_ALBEDO: [f32; 3] = [0.80, 0.72, 0.55];
const KNOT_ALBEDO: [f32; 3] = [0.72, 0.58, 0.82];

struct Args {
    samples: u32,
    denoise: bool,
    quality: bool,
    reference: u32,
    counts: Vec<u32>,
    passes: Vec<u32>,
    colour_sigmas: Vec<f32>,
    dump: Option<std::path::PathBuf>,
}

fn args() -> Args {
    let mut a = Args {
        samples: 64,
        denoise: true,
        quality: false,
        reference: 1024,
        counts: vec![8, 16, 32, 64, 128],
        passes: vec![0, 5],
        colour_sigmas: vec![DenoiseParams::default().colour_sigma],
        dump: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--samples" => a.samples = it.next().and_then(|v| v.parse().ok()).expect("--samples N"),
            "--no-denoise" => a.denoise = false,
            "--quality" => a.quality = true,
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
                    .expect("--counts 8,16,32")
            }
            "--passes" => {
                a.passes = it
                    .next()
                    .map(|v| v.split(',').filter_map(|n| n.parse().ok()).collect())
                    .expect("--passes 0,3,5")
            }
            "--dump" => a.dump = Some(it.next().expect("--dump DIR").into()),
            "--colour-sigmas" => {
                a.colour_sigmas = it
                    .next()
                    .map(|v| v.split(',').filter_map(|n| n.parse().ok()).collect())
                    .expect("--colour-sigmas 0,0.5,1")
            }
            // `cargo bench` passes `--bench`; ignore it and anything else.
            _ => {}
        }
    }
    a
}

/// How a baked piece is cleaned up and stored.
#[derive(Clone, Copy, PartialEq)]
enum Path {
    /// Context geometry: an occluder only, not baked.
    Context,
    /// Its own lightmap, cleaned up by the bench (the showcase's per-piece path).
    Piece,
    /// Packed into the shared atlas by `bake_scene_prepared`.
    Scene,
}

struct Piece {
    name: &'static str,
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    idx: Vec<u32>,
    uv1: Vec<[f32; 2]>,
    /// Per-vertex atlas page; empty means every vertex is on page 0.
    pages: Vec<u32>,
    atlas_w: u32,
    atlas_h: u32,
    atlas_count: u32,
    xf: Mat4,
    albedo: [f32; 3],
    path: Path,
    /// Encode with a dominant direction (the normal-mapped cuboid).
    directional: bool,
}

#[derive(Default)]
struct Timings {
    unwrap: Duration,
    unwraps: u32,
    gbuffer: Duration,
    gbuffers: u32,
    tracer: Duration,
    tracers: u32,
    trace: Duration,
    /// Per-piece path stages.
    denoise: Duration,
    stitch: Duration,
    dilate: Duration,
    encode: Duration,
    piece_texels: u64,
    piece_covered: u64,
    /// Scene path: orchestrator CPU (wall minus passes), split into objects and
    /// packing by the progress callback.
    scene_objects: Duration,
    scene_pack: Duration,
    scene_texels: u64,
}

/// One stitch call and what it solved.
struct StitchRow {
    name: String,
    time: Duration,
    stats: StitchStats,
}

fn main() {
    let args = args();
    let Some((device, queue)) = device_queue() else {
        eprintln!("no GPU adapter; cannot run the showcase bench");
        return;
    };
    let mut t = Timings::default();
    let mut stitches = Vec::new();

    let pieces = build_pieces(&mut t);
    let scene = build_rt_scene(&pieces);
    let settings = RtSettings {
        samples: args.samples,
        max_bounces: 4,
        denoise: false,
        seed: 0,
    };
    println!(
        "showcase bench: {} samples, denoise {}, unwrap {:.0} ms ({}x)",
        args.samples,
        if args.denoise { "on" } else { "off" },
        ms(t.unwrap),
        t.unwraps
    );
    for p in pieces.iter().filter(|p| p.path != Path::Context) {
        println!(
            "  {:<10} {:>4}x{:<4} x{} page(s), {} triangles, {}",
            p.name,
            p.atlas_w,
            p.atlas_h,
            p.atlas_count,
            p.idx.len() / 3,
            if p.path == Path::Scene {
                "scene atlas"
            } else {
                "own atlas"
            }
        );
    }

    if args.quality {
        quality(&device, &queue, &scene, &pieces, &args);
        return;
    }

    let bake_start = Instant::now();

    // Per-piece path.
    for p in pieces.iter().filter(|p| p.path == Path::Piece) {
        bake_piece(
            &device,
            &queue,
            &scene,
            &settings,
            p,
            args.denoise,
            &mut t,
            &mut stitches,
        );
    }

    // Scene path: one `bake_scene_prepared` call over the scene-atlas pieces.
    let scene_pieces: Vec<&Piece> = pieces.iter().filter(|p| p.path == Path::Scene).collect();
    let uv1: Vec<Vec<[f32; 2]>> = scene_pieces.iter().map(|p| p.uv1.clone()).collect();
    let prepared: Vec<PreparedObject> = scene_pieces
        .iter()
        .zip(&uv1)
        .map(|(p, uv)| PreparedObject {
            positions: &p.pos,
            normals: &p.nrm,
            uv1: uv,
            indices: &p.idx,
            width: p.atlas_w,
            height: p.atlas_h,
            model: p.xf.to_cols_array_2d(),
        })
        .collect();
    t.scene_texels = prepared
        .iter()
        .map(|o| u64::from(o.width) * u64::from(o.height))
        .sum();
    let gpu_clock = std::cell::Cell::new(Duration::ZERO);
    let mut passes = GpuPasses {
        device: &device,
        queue: &queue,
        scene: &scene,
        settings,
        gpu: &gpu_clock,
        gbuffer: Duration::ZERO,
        gbuffers: 0,
        tracer: Duration::ZERO,
        trace: Duration::ZERO,
        tracers: 0,
        captured: Vec::new(),
    };
    let opts = SceneBakeOptions {
        page_size: 1024,
        padding: 8,
        denoise: args.denoise,
        ..Default::default()
    };
    {
        // Each progress report closes an interval; the orchestrator's CPU time in
        // it is the wall time minus the pass time that accrued.
        let mut mark = (Instant::now(), Duration::ZERO);
        let (mut objects, mut pack) = (Duration::ZERO, Duration::ZERO);
        let bake = bake_scene_prepared_with_progress(&prepared, &mut passes, &opts, &mut |p| {
            let gpu_now = gpu_clock.get();
            let cpu = mark.0.elapsed().saturating_sub(gpu_now - mark.1);
            match p.stage {
                BakeStage::Packed => pack += cpu,
                _ => objects += cpu,
            }
            mark = (Instant::now(), gpu_now);
            BakeControl::Continue
        })
        .expect("the bake is never cancelled");
        t.scene_objects = objects;
        t.scene_pack = pack;
        println!(
            "  scene atlas: {} page(s) of {}",
            bake.layers, bake.page_size
        );
    }
    t.gbuffer += passes.gbuffer;
    t.gbuffers += passes.gbuffers;
    t.tracer += passes.tracer;
    t.tracers += passes.tracers;
    t.trace += passes.trace;
    let total = bake_start.elapsed();

    // Re-run the orchestrator's per-object stages on the inputs it was handed,
    // with the parameters `bake_scene_prepared` uses, to split its CPU time.
    let mut scene_rows = Vec::new();
    for (k, (gbuf, gi)) in passes.captured.iter().enumerate() {
        let o = &prepared[k];
        let (w, h) = (gbuf.width, gbuf.height);
        let raw = to_rgba4(&gi.irradiance);
        let covered = raw.iter().filter(|p| p[3] > 0.5).count();
        let (td, denoised) = timed(|| {
            if args.denoise {
                denoise(
                    &raw,
                    &gbuf.world_pos,
                    &gbuf.world_normal,
                    w,
                    h,
                    &DenoiseParams::default(),
                )
            } else {
                raw.clone()
            }
        });
        let (ts, (stitched, stats)) = timed(|| {
            stitch_with_stats(
                &denoised,
                w,
                h,
                &StitchGeometry {
                    positions: o.positions,
                    uv1: o.uv1,
                    indices: o.indices,
                    normals: Some(o.normals),
                },
                &StitchParams::default(),
            )
        });
        let (tdl, cleaned) = timed(|| dilate(&stitched, w, h, 6));
        let (te, _) = timed(|| encode_non_directional(w, h, &cleaned));
        stitches.push(StitchRow {
            name: format!("{} (scene)", scene_pieces[k].name),
            time: ts,
            stats,
        });
        scene_rows.push((scene_pieces[k].name, w, h, covered, td, ts, tdl, te));
    }

    // Report.
    let piece_cleanup = t.denoise + t.stitch + t.dilate + t.encode;
    let gpu = t.gbuffer + t.tracer + t.trace;
    println!("\nwall {:.0} ms for the bake (unwrap excluded)", ms(total));
    println!(
        "  GPU: {:.0} ms = gbuffer {:.0} ({}x) + tracer setup {:.0} ({}x) + trace {:.0}",
        ms(gpu),
        ms(t.gbuffer),
        t.gbuffers,
        ms(t.tracer),
        t.tracers,
        ms(t.trace)
    );
    println!(
        "  per-piece cleanup: {:.0} ms = denoise {:.0} + stitch {:.0} + dilate {:.0} + encode {:.0} \
         ({:.2} atlas Mtexel, {:.2} covered; {:.0} ms/atlas Mtexel)",
        ms(piece_cleanup),
        ms(t.denoise),
        ms(t.stitch),
        ms(t.dilate),
        ms(t.encode),
        t.piece_texels as f64 / 1e6,
        t.piece_covered as f64 / 1e6,
        ms(piece_cleanup) / (t.piece_texels as f64 / 1e6).max(1e-9),
    );
    println!(
        "  scene orchestrator CPU: {:.0} ms objects + {:.0} ms pack ({:.2} atlas Mtexel; {:.0} ms/atlas Mtexel)",
        ms(t.scene_objects),
        ms(t.scene_pack),
        t.scene_texels as f64 / 1e6,
        ms(t.scene_objects) / (t.scene_texels as f64 / 1e6).max(1e-9),
    );
    let other = total.saturating_sub(gpu + piece_cleanup + t.scene_objects + t.scene_pack);
    println!(
        "  other (copies, scene setup, per-piece bookkeeping): {:.0} ms",
        ms(other)
    );

    println!("\nscene objects, stages re-run on the captured inputs:");
    println!(
        "  {:<10} {:>9} {:>8} | {:>8} {:>8} {:>8} {:>8}",
        "object", "atlas", "covered", "denoise", "stitch", "dilate", "encode"
    );
    let mut sum = [Duration::ZERO; 4];
    for (name, w, h, covered, td, ts, tdl, te) in &scene_rows {
        println!(
            "  {:<10} {:>9} {:>8} | {:>8.0} {:>8.0} {:>8.0} {:>8.0}",
            name,
            format!("{w}x{h}"),
            covered,
            ms(*td),
            ms(*ts),
            ms(*tdl),
            ms(*te)
        );
        for (s, d) in sum.iter_mut().zip([*td, *ts, *tdl, *te]) {
            *s += d;
        }
    }
    let rerun: Duration = sum.iter().sum();
    println!(
        "  re-run sum {:.0} ms (orchestrator measured {:.0} ms); stitch is {:.0}% of it",
        ms(rerun),
        ms(t.scene_objects),
        100.0 * sum[1].as_secs_f64() / rerun.as_secs_f64().max(1e-9),
    );

    let all_stitch: Duration = t.stitch + sum[1];
    let cpu = piece_cleanup + rerun;
    println!(
        "\nstitch overall: {:.0} ms, {:.0}% of all cleanup CPU and {:.0}% of the bake wall",
        ms(all_stitch),
        100.0 * all_stitch.as_secs_f64() / cpu.as_secs_f64().max(1e-9),
        100.0 * all_stitch.as_secs_f64() / total.as_secs_f64().max(1e-9),
    );
    println!(
        "  {:<20} {:>8} | {:>7} {:>6} {:>17} {:>8}",
        "call", "ms", "vars", "rows", "iters", "resid"
    );
    for s in &stitches {
        println!(
            "  {:<20} {:>8.0} | {:>7} {:>6} {:>17} {:>8.1e}",
            s.name,
            ms(s.time),
            s.stats.variables,
            s.stats.seam_rows,
            format!("{:?}", s.stats.iterations),
            s.stats.residual.iter().cloned().fold(0.0, f32::max),
        );
    }
}

/// The per-piece path, as the showcase's `trace_all` plus `encode_all`: each
/// page gets its own G-buffer and GI solve, then denoise per page, one stitch
/// over the pages stacked into a tall atlas (so cross-page cuts are stitched
/// too), and dilate and encode per page.
#[allow(clippy::too_many_arguments)]
fn bake_piece(
    device: &gpu::Device,
    queue: &gpu::Queue,
    scene: &RtScene,
    settings: &RtSettings,
    p: &Piece,
    do_denoise: bool,
    t: &mut Timings,
    stitches: &mut Vec<StitchRow>,
) {
    let (aw, ah) = (p.atlas_w, p.atlas_h);
    let pages = p.atlas_count.max(1);
    let page_texels = (aw * ah) as usize;
    let mut raw = Vec::new();
    let mut dir = Vec::new();
    let mut gpos = Vec::new();
    let mut gnrm = Vec::new();
    for page in 0..pages {
        let idx = page_indices(&p.idx, &p.pages, page);
        if idx.is_empty() {
            raw.push(Vec::new());
            dir.push(Vec::new());
            gpos.push(Vec::new());
            gnrm.push(Vec::new());
            continue;
        }
        let s = Instant::now();
        let gbuf = rasterize_texel_gbuffer(
            device,
            queue,
            &TexelGeometry {
                positions: &p.pos,
                normals: &p.nrm,
                uv1: &p.uv1,
                indices: &idx,
                model: p.xf,
            },
            aw,
            ah,
        );
        t.gbuffer += s.elapsed();
        t.gbuffers += 1;
        let s = Instant::now();
        let mut tracer = Tracer::new(device, queue, scene);
        t.tracer += s.elapsed();
        t.tracers += 1;
        let s = Instant::now();
        let bake = tracer.bake_directional(
            device,
            queue,
            &TexelSurfaces {
                width: gbuf.width,
                height: gbuf.height,
                world_pos: &gbuf.world_pos,
                world_normal: &gbuf.world_normal,
            },
            settings,
        );
        t.trace += s.elapsed();
        raw.push(to_rgba4(&bake.irradiance));
        dir.push(to_rgba4(&bake.direction));
        gpos.push(gbuf.world_pos);
        gnrm.push(gbuf.world_normal);
    }

    let mut denoised = Vec::new();
    for page in 0..pages as usize {
        if raw[page].is_empty() {
            denoised.push(vec![[0.0f32; 4]; page_texels]);
            continue;
        }
        t.piece_texels += page_texels as u64;
        t.piece_covered += raw[page].iter().filter(|p| p[3] > 0.5).count() as u64;
        let (d, out) = timed(|| {
            if do_denoise {
                denoise(
                    &raw[page],
                    &gpos[page],
                    &gnrm[page],
                    aw,
                    ah,
                    &DenoiseParams::default(),
                )
            } else {
                raw[page].clone()
            }
        });
        t.denoise += d;
        denoised.push(out);
    }

    let stacked: Vec<[f32; 4]> = denoised.concat();
    let inv = 1.0 / pages as f32;
    let uv_stacked: Vec<[f32; 2]> = p
        .uv1
        .iter()
        .enumerate()
        .map(|(v, u)| {
            let page = p.pages.get(v).copied().unwrap_or(0).min(pages - 1) as f32;
            [u[0], (u[1] + page) * inv]
        })
        .collect();
    let (ts, (stitched, stats)) = timed(|| {
        stitch_with_stats(
            &stacked,
            aw,
            ah * pages,
            &StitchGeometry {
                positions: &p.pos,
                uv1: &uv_stacked,
                indices: &p.idx,
                normals: Some(&p.nrm),
            },
            &StitchParams::default(),
        )
    });
    t.stitch += ts;
    stitches.push(StitchRow {
        name: format!("{} (piece)", p.name),
        time: ts,
        stats,
    });

    for page in 0..pages as usize {
        if raw[page].is_empty() {
            continue;
        }
        let band = &stitched[page * page_texels..(page + 1) * page_texels];
        let (d, cleaned) = timed(|| dilate(band, aw, ah, 6));
        t.dilate += d;
        let (d, _) = timed(|| {
            encode(
                aw,
                ah,
                &cleaned,
                Some(&dir[page]),
                &gnrm[page],
                if p.directional {
                    Encoding::DominantDirection
                } else {
                    Encoding::NonDirectional
                },
            )
        });
        t.encode += d;
    }
}

/// One baked piece's inputs for the quality sweep: its G-buffer per page.
struct QualityPiece<'a> {
    piece: &'a Piece,
    gbufs: Vec<Option<viewport_lib::bake::TexelGBuffer>>,
}

/// Trace every page of `q` at `samples` with `seed`. Returns the raw page
/// atlases (empty for a page with no charts) and the trace time.
fn trace_for_quality(
    device: &gpu::Device,
    queue: &gpu::Queue,
    tracer: &mut Tracer,
    q: &QualityPiece,
    samples: u32,
    seed: u32,
) -> (Vec<Vec<[f32; 4]>>, Duration) {
    let settings = RtSettings {
        samples,
        max_bounces: 4,
        denoise: false,
        seed,
    };
    let mut trace = Duration::ZERO;
    let pages = q
        .gbufs
        .iter()
        .map(|g| {
            let Some(g) = g else { return Vec::new() };
            let s = Instant::now();
            let bake = tracer.bake_directional(
                device,
                queue,
                &TexelSurfaces {
                    width: g.width,
                    height: g.height,
                    world_pos: &g.world_pos,
                    world_normal: &g.world_normal,
                },
                &settings,
            );
            trace += s.elapsed();
            to_rgba4(&bake.irradiance)
        })
        .collect();
    (pages, trace)
}

/// Denoise each page with `passes` a-trous passes (none for 0), then stitch the
/// pages stacked, as the bake does. Returns the stacked atlas.
fn clean_for_quality(
    q: &QualityPiece,
    raw: &[Vec<[f32; 4]>],
    passes: u32,
    colour_sigma: f32,
) -> Vec<[f32; 4]> {
    let p = q.piece;
    let (aw, ah) = (p.atlas_w, p.atlas_h);
    let pages = p.atlas_count.max(1);
    let page_texels = (aw * ah) as usize;
    let params = DenoiseParams {
        iterations: passes,
        colour_sigma,
        ..DenoiseParams::default()
    };
    let mut stacked = Vec::with_capacity(page_texels * pages as usize);
    for (r, g) in raw.iter().zip(&q.gbufs) {
        match g {
            Some(g) if passes > 0 => {
                stacked.extend(denoise(r, &g.world_pos, &g.world_normal, aw, ah, &params))
            }
            Some(_) => stacked.extend_from_slice(r),
            None => stacked.extend(std::iter::repeat_n([0.0f32; 4], page_texels)),
        }
    }
    let inv = 1.0 / pages as f32;
    let uv: Vec<[f32; 2]> = p
        .uv1
        .iter()
        .enumerate()
        .map(|(v, u)| {
            let page = p.pages.get(v).copied().unwrap_or(0).min(pages - 1) as f32;
            [u[0], (u[1] + page) * inv]
        })
        .collect();
    let geom = StitchGeometry {
        positions: &p.pos,
        uv1: &uv,
        indices: &p.idx,
        normals: Some(&p.nrm),
    };
    stitch_with_stats(&stacked, aw, ah * pages, &geom, &StitchParams::default()).0
}

/// Error sums of an atlas against the reference, over texels covered in both.
#[derive(Default, Clone, Copy)]
struct ErrSum {
    sq: f64,
    ref_sq: f64,
    code_abs: f64,
    texels: u64,
}

impl ErrSum {
    fn add(&mut self, out: &[[f32; 4]], reference: &[[f32; 4]], codes: &mut Vec<f32>) {
        // Displayed radiance is E / pi (the renderer multiplies by albedo).
        let inv_pi = 1.0 / std::f32::consts::PI;
        let code = |v: f32| {
            let v = (v * inv_pi).max(0.0);
            255.0 * (v / (1.0 + v)).powf(1.0 / 2.2)
        };
        for (o, r) in out.iter().zip(reference) {
            if o[3] <= 0.5 || r[3] <= 0.5 {
                continue;
            }
            for c in 0..3 {
                let d = f64::from(o[c] - r[c]);
                self.sq += d * d;
                self.ref_sq += f64::from(r[c]) * f64::from(r[c]);
                let e = (code(o[c]) - code(r[c])).abs();
                self.code_abs += f64::from(e);
                codes.push(e);
            }
            self.texels += 1;
        }
    }

    fn rel_rmse(&self) -> f64 {
        (self.sq / self.ref_sq.max(1e-30)).sqrt()
    }

    fn mean_code(&self) -> f64 {
        self.code_abs / (self.texels as f64 * 3.0).max(1.0)
    }
}

fn percentile(v: &mut [f32], q: f64) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let k = ((v.len() - 1) as f64 * q).round() as usize;
    *v.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
}

/// The `--quality` sweep: error against a high-sample reference, per sample
/// count, with and without the denoiser.
fn quality(
    device: &gpu::Device,
    queue: &gpu::Queue,
    scene: &RtScene,
    pieces: &[Piece],
    args: &Args,
) {
    let baked: Vec<QualityPiece> = pieces
        .iter()
        .filter(|p| p.path != Path::Context)
        .map(|p| QualityPiece {
            piece: p,
            gbufs: (0..p.atlas_count.max(1))
                .map(|page| {
                    let idx = page_indices(&p.idx, &p.pages, page);
                    (!idx.is_empty()).then(|| {
                        rasterize_texel_gbuffer(
                            device,
                            queue,
                            &TexelGeometry {
                                positions: &p.pos,
                                normals: &p.nrm,
                                uv1: &p.uv1,
                                indices: &idx,
                                model: p.xf,
                            },
                            p.atlas_w,
                            p.atlas_h,
                        )
                    })
                })
                .collect(),
        })
        .collect();
    let mut tracer = Tracer::new(device, queue, scene);

    let s = Instant::now();
    let reference: Vec<Vec<[f32; 4]>> = baked
        .iter()
        .map(|q| {
            let (raw, _) = trace_for_quality(device, queue, &mut tracer, q, args.reference, 7919);
            clean_for_quality(q, &raw, 0, 0.0)
        })
        .collect();
    if let Some(dir) = &args.dump {
        std::fs::create_dir_all(dir).expect("create --dump directory");
        for (q, r) in baked.iter().zip(&reference) {
            write_atlas(dir, q, r, &format!("ref{}", args.reference));
        }
    }
    println!(
        "\nquality: reference {} samples ({:.1} s), all {} baked pieces, covered texels only",
        args.reference,
        s.elapsed().as_secs_f64(),
        baked.len()
    );
    println!(
        "  {:>7} {:>9} {:>7} {:>7} | {:>9} {:>9} {:>9}",
        "samples", "trace ms", "passes", "sigma", "rmse", "code", "p99"
    );
    for &n in &args.counts {
        let mut trace = Duration::ZERO;
        let raws: Vec<Vec<Vec<[f32; 4]>>> = baked
            .iter()
            .map(|q| {
                let (raw, t) = trace_for_quality(device, queue, &mut tracer, q, n, 1);
                trace += t;
                raw
            })
            .collect();
        for &passes in &args.passes {
            // Colour sigma does nothing without a pass, so the raw row runs once.
            let sigmas: &[f32] = if passes == 0 {
                &[0.0]
            } else {
                &args.colour_sigmas
            };
            for &sigma in sigmas {
                let mut e = ErrSum::default();
                let mut codes = Vec::new();
                for ((q, raw), r) in baked.iter().zip(&raws).zip(&reference) {
                    let out = clean_for_quality(q, raw, passes, sigma);
                    e.add(&out, r, &mut codes);
                    if let Some(dir) = &args.dump {
                        write_atlas(dir, q, &out, &format!("{n}spp_p{passes}_s{sigma}"));
                    }
                }
                println!(
                    "  {:>7} {:>9.0} {:>7} {:>7} | {:>8.2}% {:>9.2} {:>9.1}",
                    n,
                    ms(trace),
                    passes,
                    sigma,
                    100.0 * e.rel_rmse(),
                    e.mean_code(),
                    percentile(&mut codes, 0.99),
                );
            }
        }
    }
    println!(
        "  passes: a-trous denoise passes (0 = raw); sigma: colour edge-stopping (0 = off); rmse: relative to the reference \
         radiance; code: mean |difference| in 8-bit display values; p99: 99th percentile of that"
    );
}

/// The showcase's G-buffer and GI passes for `bake_scene_prepared`, timed, and
/// keeping a copy of what they returned so the orchestrator's stages can be
/// re-run on the same inputs.
struct GpuPasses<'a> {
    device: &'a gpu::Device,
    queue: &'a gpu::Queue,
    scene: &'a RtScene,
    settings: RtSettings,
    /// All pass time so far, shared with the progress callback.
    gpu: &'a std::cell::Cell<Duration>,
    gbuffer: Duration,
    gbuffers: u32,
    tracer: Duration,
    trace: Duration,
    tracers: u32,
    captured: Vec<(TexelGbuffer, GiBake)>,
}

impl SceneBakePasses for GpuPasses<'_> {
    fn texel_gbuffer(&mut self, geom: &BakeGeometry<'_>, width: u32, height: u32) -> TexelGbuffer {
        let s = Instant::now();
        let g = rasterize_texel_gbuffer(
            self.device,
            self.queue,
            &TexelGeometry {
                positions: geom.positions,
                normals: geom.normals,
                uv1: geom.uv1,
                indices: geom.indices,
                model: Mat4::from_cols_array_2d(&geom.model),
            },
            width,
            height,
        );
        let d = s.elapsed();
        self.gbuffer += d;
        self.gbuffers += 1;
        self.gpu.set(self.gpu.get() + d);
        TexelGbuffer {
            width: g.width,
            height: g.height,
            world_pos: g.world_pos,
            world_normal: g.world_normal,
        }
    }

    fn solve_gi(&mut self, gbuffer: &TexelGbuffer) -> GiBake {
        let s = Instant::now();
        let mut tracer = Tracer::new(self.device, self.queue, self.scene);
        let d = s.elapsed();
        self.tracer += d;
        self.tracers += 1;
        let s = Instant::now();
        let bake = tracer.bake_directional(
            self.device,
            self.queue,
            &TexelSurfaces {
                width: gbuffer.width,
                height: gbuffer.height,
                world_pos: &gbuffer.world_pos,
                world_normal: &gbuffer.world_normal,
            },
            &self.settings,
        );
        let d2 = s.elapsed();
        self.trace += d2;
        self.gpu.set(self.gpu.get() + d + d2);
        // Copy outside the timed region: the clone is bench bookkeeping.
        self.captured.push((
            TexelGbuffer {
                width: gbuffer.width,
                height: gbuffer.height,
                world_pos: gbuffer.world_pos.clone(),
                world_normal: gbuffer.world_normal.clone(),
            },
            GiBake {
                irradiance: bake.irradiance.clone(),
            },
        ));
        GiBake {
            irradiance: bake.irradiance,
        }
    }
}

/// The showcase's room: baked heroes plus coloured context walls.
fn build_pieces(t: &mut Timings) -> Vec<Piece> {
    let hp = std::f32::consts::FRAC_PI_2;
    let mut pieces = vec![plain_piece(
        "floor",
        &primitives::plane(20.0, 14.0),
        Mat4::IDENTITY,
        FLOOR_ALBEDO,
        Path::Scene,
    )];
    // The four heroes unwrap together, as the showcase does.
    let torus = primitives::torus(1.9, 0.7, 64, 32);
    let sphere = primitives::icosphere(1.5, 4);
    let cube = primitives::cuboid(2.4, 2.4, 2.4);
    let knot = primitives::torus(1.3, 0.5, 96, 48);
    let mut uns = unwrap_batch(
        &[(&torus, 0.0), (&sphere, 0.0), (&cube, 0.0), (&knot, 48.0)],
        t,
    )
    .into_iter();
    let mut next = || uns.next().expect("one unwrap per hero");
    pieces.push(piece_from_unwrap(
        "torus",
        next(),
        Mat4::from_translation(Vec3::new(0.0, 1.0, 1.1)) * Mat4::from_rotation_x(0.35),
        TORUS_ALBEDO,
        Path::Scene,
    ));
    pieces.push(piece_from_unwrap(
        "icosphere",
        next(),
        Mat4::from_translation(Vec3::new(-4.6, -1.5, 1.5)),
        SPHERE_ALBEDO,
        Path::Scene,
    ));
    let mut cuboid = piece_from_unwrap(
        "cuboid",
        next(),
        Mat4::from_translation(Vec3::new(4.8, -1.2, 1.2)) * Mat4::from_rotation_z(0.5),
        BOX_ALBEDO,
        Path::Piece,
    );
    cuboid.directional = true;
    pieces.push(cuboid);
    // Raise the density until the fine torus spills onto a second page.
    let mut tpu = 48.0f32;
    let mut knot_un = next();
    while knot_un.atlas_count < 2 && tpu < 320.0 {
        tpu *= 1.3;
        knot_un = unwrap_batch(&[(&knot, tpu)], t).remove(0);
    }
    pieces.push(piece_from_unwrap(
        "fine torus",
        knot_un,
        Mat4::from_translation(Vec3::new(0.0, -4.2, 1.35)) * Mat4::from_rotation_x(1.1),
        KNOT_ALBEDO,
        Path::Piece,
    ));
    let side = primitives::plane(14.0, 7.0);
    pieces.push(plain_piece(
        "red wall",
        &side,
        Mat4::from_translation(Vec3::new(-10.0, 0.0, 3.5)) * Mat4::from_rotation_y(hp),
        RED,
        Path::Context,
    ));
    pieces.push(plain_piece(
        "green wall",
        &side,
        Mat4::from_translation(Vec3::new(10.0, 0.0, 3.5)) * Mat4::from_rotation_y(-hp),
        GREEN,
        Path::Context,
    ));
    pieces.push(plain_piece(
        "back wall",
        &primitives::plane(20.0, 7.0),
        Mat4::from_translation(Vec3::new(0.0, 7.0, 3.5)) * Mat4::from_rotation_x(-hp),
        BACK,
        Path::Context,
    ));
    pieces
}

/// A piece that keeps its own `[0, 1]` UVs as its lightmap UV (one chart).
fn plain_piece(
    name: &'static str,
    mesh: &MeshData,
    xf: Mat4,
    albedo: [f32; 3],
    path: Path,
) -> Piece {
    Piece {
        name,
        pos: mesh.positions.clone(),
        nrm: mesh.normals.clone(),
        idx: mesh.indices.clone(),
        uv1: mesh.uvs.clone().unwrap_or_default(),
        pages: Vec::new(),
        atlas_w: ATLAS,
        atlas_h: ATLAS,
        atlas_count: 1,
        xf,
        albedo,
        path,
        directional: false,
    }
}

/// Unwrap several meshes at once with the showcase's options, each at its own
/// density, results in order.
fn unwrap_batch(meshes: &[(&MeshData, f32)], t: &mut Timings) -> Vec<UnwrapResult> {
    let jobs: Vec<_> = meshes
        .iter()
        .map(|(mesh, tpu)| {
            (
                UnwrapInput {
                    positions: &mesh.positions,
                    normals: Some(&mesh.normals),
                    indices: &mesh.indices,
                },
                UnwrapOptions {
                    resolution: ATLAS,
                    texels_per_unit: *tpu,
                    padding: 6,
                    ..Default::default()
                },
            )
        })
        .collect();
    let s = Instant::now();
    let out = unwrap_many(&jobs)
        .into_iter()
        .map(|r| r.expect("unwrap"))
        .collect();
    t.unwrap += s.elapsed();
    t.unwraps += jobs.len() as u32;
    out
}

/// A baked piece from an unwrap result.
fn piece_from_unwrap(
    name: &'static str,
    un: UnwrapResult,
    xf: Mat4,
    albedo: [f32; 3],
    path: Path,
) -> Piece {
    Piece {
        name,
        pos: un.positions,
        nrm: un.normals,
        idx: un.indices,
        uv1: un.uv1,
        pages: un
            .atlas_index
            .iter()
            .map(|&a| if a == u32::MAX { 0 } else { a })
            .collect(),
        atlas_w: un.width,
        atlas_h: un.height,
        atlas_count: un.atlas_count.max(1),
        xf,
        albedo,
        path,
        directional: false,
    }
}

/// The trace scene: every piece as an occluder, a dim sky and the directional
/// key (the showcase's Baked GI mode).
fn build_rt_scene(pieces: &[Piece]) -> RtScene {
    let mut scene = RtScene::new();
    scene.set_sky([0.16, 0.18, 0.24], [0.03, 0.03, 0.04]);
    for p in pieces {
        let nm = Mat3::from_mat4(p.xf);
        let wp: Vec<Vec3> = p
            .pos
            .iter()
            .map(|v| p.xf.transform_point3(Vec3::from_array(*v)))
            .collect();
        let wn: Vec<Vec3> = p
            .nrm
            .iter()
            .map(|n| (nm * Vec3::from_array(*n)).normalize_or_zero())
            .collect();
        scene.add_mesh(
            &wp,
            &p.idx,
            Some(&wn),
            RtMaterial {
                base_colour: Colour::from_linear_rgb_array(p.albedo),
                roughness: 0.9,
                ..RtMaterial::default()
            },
        );
    }
    scene.add_light(RtLight::Directional {
        direction: LIGHT_DIR.normalize().to_array(),
        colour: Colour::linear_rgb(2.1, 2.05, 1.9),
    });
    scene
}

/// Indices of the triangles on atlas `page` (all three vertices of a triangle
/// share a page). An empty `pages` means one page holding everything.
fn page_indices(idx: &[u32], pages: &[u32], page: u32) -> Vec<u32> {
    if pages.is_empty() {
        return idx.to_vec();
    }
    idx.chunks_exact(3)
        .filter(|t| pages[t[0] as usize] == page)
        .flat_map(|t| t.iter().copied())
        .collect()
}

fn timed<T>(f: impl FnOnce() -> T) -> (Duration, T) {
    let s = Instant::now();
    let out = f();
    (s.elapsed(), out)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn to_rgba4(rgba: &[f32]) -> Vec<[f32; 4]> {
    rgba.chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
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

/// Write a piece's stacked atlas as a binary PPM, displayed the way the
/// renderer shows it (E / pi, Reinhard, gamma 2.2); empty texels are dark grey.
fn write_atlas(dir: &std::path::Path, q: &QualityPiece, atlas: &[[f32; 4]], tag: &str) {
    let p = q.piece;
    let (w, h) = (p.atlas_w, p.atlas_h * p.atlas_count.max(1));
    let inv_pi = 1.0 / std::f32::consts::PI;
    let mut bytes = format!("P6\n{w} {h}\n255\n").into_bytes();
    for px in atlas {
        if px[3] <= 0.5 {
            bytes.extend_from_slice(&[40, 40, 40]);
            continue;
        }
        for c in &px[..3] {
            let v = (c * inv_pi).max(0.0);
            bytes.push((255.0 * (v / (1.0 + v)).powf(1.0 / 2.2)).round().min(255.0) as u8);
        }
    }
    let name = format!("{}_{tag}.ppm", p.name.replace(' ', "_"));
    std::fs::write(dir.join(name), bytes).expect("write atlas");
}
