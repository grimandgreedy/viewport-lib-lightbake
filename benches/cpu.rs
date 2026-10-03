//! CPU bench of every stage of a bake, with no GPU.
//!
//! The texel G-buffer and GI solve are replaced by the CPU stand-ins in
//! `tests/support/fixture.rs`, so this measures exactly the work this crate does
//! on meshes like the viewport-lib showcase's: per object it times unwrap,
//! denoise, stitch, dilate and encode (fastest of `--repeat` runs, which holds up
//! better than a median when other work shares the machine) and reports the
//! size and convergence of each stitch solve. It then runs the same objects
//! through `bake_scene_prepared` end to end and reports the orchestrator's own
//! CPU time (wall time minus the stand-in passes), which should match the sum of
//! the stages.
//!
//! Run:
//!   cargo bench --bench cpu
//!   cargo bench --bench cpu -- --res 1024 --repeat 1 --threads 1
//!
//! For a profile, build it with `cargo bench --bench cpu --no-run` and record the
//! printed executable with `samply record <exe> --res 512 --repeat 1`; the bench
//! profile keeps debug info for symbols.

#[path = "../tests/support/fixture.rs"]
mod fixture;

use std::time::{Duration, Instant};
use viewport_lib_lightbake::denoise::{DenoiseParams, denoise, dilate};
use viewport_lib_lightbake::encode::encode_non_directional;
use viewport_lib_lightbake::stitch::{
    StitchGeometry, StitchParams, StitchStats, stitch_with_stats,
};
use viewport_lib_lightbake::{BakeGeometry, PreparedObject, SceneBakeOptions, bake_scene_prepared};

struct Args {
    res: u32,
    repeat: usize,
    threads: usize,
}

fn args() -> Args {
    let mut a = Args {
        res: 512,
        repeat: 3,
        threads: 0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--res" => a.res = it.next().and_then(|v| v.parse().ok()).expect("--res N"),
            "--repeat" => a.repeat = it.next().and_then(|v| v.parse().ok()).expect("--repeat N"),
            "--threads" => a.threads = it.next().and_then(|v| v.parse().ok()).expect("--threads N"),
            // `cargo bench` passes `--bench`; ignore it and anything else.
            _ => {}
        }
    }
    a.repeat = a.repeat.max(1);
    a
}

/// Fastest wall time of `f` over `n` runs, and the last run's result.
fn best<T>(n: usize, mut f: impl FnMut() -> T) -> (Duration, T) {
    let mut times = Vec::with_capacity(n);
    let mut last = None;
    for _ in 0..n {
        let t = Instant::now();
        last = Some(f());
        times.push(t.elapsed());
    }
    (times.into_iter().min().unwrap(), last.unwrap())
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

struct Row {
    name: &'static str,
    size: (u32, u32),
    covered: usize,
    unwrap: Duration,
    denoise: Duration,
    stitch: Duration,
    dilate: Duration,
    encode: Duration,
    stats: StitchStats,
}

fn main() {
    let args = args();
    viewport_lib_lightbake::set_threads(args.threads);
    println!(
        "lightbake cpu bench: unwrap resolution {}, {} thread(s), fastest of {} run(s)\n",
        args.res,
        viewport_lib_lightbake::threads(),
        args.repeat
    );

    let objects = fixture::scene_objects();
    let unwraps: Vec<_> = objects
        .iter()
        .map(|o| best(1, || fixture::unwrap_mesh(&o.mesh, args.res)))
        .collect();

    let mut rows = Vec::new();
    for (o, (unwrap_time, un)) in objects.iter().zip(&unwraps) {
        let (w, h) = (un.width, un.height);
        if un.atlas_count > 1 {
            println!(
                "note: {} spilled onto {} pages; only page 0 is baked",
                o.name, un.atlas_count
            );
        }
        let gbuf = fixture::rasterise(
            &BakeGeometry {
                positions: &un.positions,
                normals: &un.normals,
                uv1: &un.uv1,
                indices: &un.indices,
                model: o.model,
            },
            w,
            h,
        );
        let raw = fixture::to_rgba4(&fixture::synthetic_gi(&gbuf, 1).irradiance);
        let covered = raw.iter().filter(|p| p[3] > 0.5).count();

        // The same stages and parameters `bake_scene_prepared` runs per object.
        let (t_denoise, denoised) = best(args.repeat, || {
            denoise(
                &raw,
                &gbuf.world_pos,
                &gbuf.world_normal,
                w,
                h,
                &DenoiseParams::default(),
            )
        });
        let geom = StitchGeometry {
            positions: &un.positions,
            uv1: &un.uv1,
            indices: &un.indices,
        };
        let (t_stitch, (stitched, stats)) = best(args.repeat, || {
            stitch_with_stats(&denoised, w, h, &geom, &StitchParams::default())
        });
        let (t_dilate, cleaned) = best(args.repeat, || dilate(&stitched, w, h, 6));
        let (t_encode, _) = best(args.repeat, || encode_non_directional(w, h, &cleaned));

        rows.push(Row {
            name: o.name,
            size: (w, h),
            covered,
            unwrap: *unwrap_time,
            denoise: t_denoise,
            stitch: t_stitch,
            dilate: t_dilate,
            encode: t_encode,
            stats,
        });
    }

    println!(
        "{:<11} {:>9} {:>8} | {:>8} {:>8} {:>8} {:>8} {:>8} | {:>7} {:>6} {:>11} {:>8}",
        "object",
        "atlas",
        "Mtexel",
        "unwrap",
        "denoise",
        "stitch",
        "dilate",
        "encode",
        "vars",
        "rows",
        "iters",
        "resid"
    );
    let mut sum = [Duration::ZERO; 5];
    let (mut texels, mut covered) = (0u64, 0u64);
    for r in &rows {
        println!(
            "{:<11} {:>9} {:>8.3} | {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} | {:>7} {:>6} {:>11} {:>8.1e}",
            r.name,
            format!("{}x{}", r.size.0, r.size.1),
            r.covered as f64 / 1e6,
            ms(r.unwrap),
            ms(r.denoise),
            ms(r.stitch),
            ms(r.dilate),
            ms(r.encode),
            r.stats.variables,
            r.stats.seam_rows,
            format!("{:?}", r.stats.iterations),
            r.stats.residual.iter().cloned().fold(0.0, f32::max),
        );
        for (s, d) in sum
            .iter_mut()
            .zip([r.unwrap, r.denoise, r.stitch, r.dilate, r.encode])
        {
            *s += d;
        }
        texels += u64::from(r.size.0) * u64::from(r.size.1);
        covered += r.covered as u64;
    }
    let cleanup = sum[1] + sum[2] + sum[3] + sum[4];
    println!(
        "{:<11} {:>9} {:>8.3} | {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} |",
        "total",
        "",
        covered as f64 / 1e6,
        ms(sum[0]),
        ms(sum[1]),
        ms(sum[2]),
        ms(sum[3]),
        ms(sum[4]),
    );
    let share = |d: Duration| 100.0 * d.as_secs_f64() / cleanup.as_secs_f64().max(1e-9);
    println!(
        "\ncleanup (denoise+stitch+dilate+encode): {:.1} ms; denoise {:.0}%, stitch {:.0}%, dilate {:.0}%, encode {:.0}%",
        ms(cleanup),
        share(sum[1]),
        share(sum[2]),
        share(sum[3]),
        share(sum[4]),
    );
    println!(
        "cleanup rate: {:.0} ms per covered Mtexel, {:.0} ms per atlas Mtexel ({:.2} Mtexel of atlas)",
        ms(cleanup) / (covered as f64 / 1e6),
        ms(cleanup) / (texels as f64 / 1e6),
        texels as f64 / 1e6,
    );

    // End to end through the orchestrator, with the stand-in passes subtracted.
    let prepared: Vec<PreparedObject> = objects
        .iter()
        .zip(&unwraps)
        .map(|(o, (_, un))| PreparedObject {
            positions: &un.positions,
            normals: &un.normals,
            uv1: &un.uv1,
            indices: &un.indices,
            width: un.width,
            height: un.height,
            model: o.model,
        })
        .collect();
    let page = rows
        .iter()
        .map(|r| r.size.0.max(r.size.1))
        .max()
        .unwrap_or(1);
    let opts = SceneBakeOptions {
        page_size: page.next_power_of_two(),
        ..Default::default()
    };
    let (wall, passes) = best(args.repeat, || {
        let mut passes = fixture::CpuPasses::new(1);
        bake_scene_prepared(&prepared, &mut passes, &opts);
        passes.pass_time
    });
    println!(
        "\nbake_scene_prepared: {:.1} ms wall, {:.1} ms stand-in passes, {:.1} ms crate CPU (stage sum {:.1} ms)",
        ms(wall),
        ms(passes),
        ms(wall.saturating_sub(passes)),
        ms(cleanup),
    );
}
