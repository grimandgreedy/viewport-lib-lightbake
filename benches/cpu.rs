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
//! With `--objects N` it instead bakes a level-sized scene: N props from the
//! fixture's prop library at `--density` texels per unit (default 32) on
//! `--page` pages (default 2048), plus `--big K` 100 x 100 planes. It unwraps
//! them (`unwrap_many`), bakes them through `bake_scene_prepared_with_progress`
//! with the stand-in passes, then again through `SceneBakeJob::step` with passes
//! that take `--latency` polls (default 3), as against a GPU, and reports sizes,
//! times and the most object cleanups in flight at once. Peak memory and CPU
//! time need the OS: run the printed executable under `/usr/bin/time -l`
//! (macOS) or `/usr/bin/time -v` (Linux).
//!
//!   cargo bench --bench cpu -- --objects 3000 --density 32
//!   cargo bench --bench cpu -- --objects 3000 --density 32 --big 2 --page 2048
//!
//! With `--unwrap` it unwraps every mesh of the unwrap test set under each of
//! its option sets, natively and through xatlas, and prints the time and the comparison metrics from
//! `tests/support/unwrap_check.rs`: charts, pages, atlas size, seam length,
//! fill, stretch, density spread and the narrowest gutter.
//!
//!   cargo bench --bench cpu -- --unwrap
//!
//! For a profile, build it with `cargo bench --bench cpu --no-run` and record the
//! printed executable with `samply record <exe> --res 512 --repeat 1`; the bench
//! profile keeps debug info for symbols.

#[path = "../tests/support/fixture.rs"]
mod fixture;
#[path = "../tests/support/unwrap_check.rs"]
mod unwrap_check;

use std::time::{Duration, Instant};
use viewport_lib_lightbake::denoise::{DenoiseParams, denoise, dilate};
use viewport_lib_lightbake::encode::encode_non_directional;
use viewport_lib_lightbake::stitch::{
    StitchGeometry, StitchParams, StitchStats, stitch_with_stats,
};
use viewport_lib_lightbake::{
    BakeControl, BakeGeometry, BakeStage, PreparedObject, SceneBakeJob, SceneBakeOptions,
    UnwrapError, UnwrapInput, UnwrapOptions, UnwrapResult, bake_scene_prepared,
    bake_scene_prepared_with_progress, unwrap_many,
};

struct Args {
    res: u32,
    repeat: usize,
    threads: usize,
    objects: usize,
    density: f32,
    page: u32,
    big: usize,
    latency: u32,
    unwrap: bool,
}

fn args() -> Args {
    let mut a = Args {
        res: 512,
        repeat: 3,
        threads: 0,
        objects: 0,
        density: 32.0,
        page: 2048,
        big: 0,
        latency: 3,
        unwrap: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--res" => a.res = it.next().and_then(|v| v.parse().ok()).expect("--res N"),
            "--repeat" => a.repeat = it.next().and_then(|v| v.parse().ok()).expect("--repeat N"),
            "--threads" => a.threads = it.next().and_then(|v| v.parse().ok()).expect("--threads N"),
            "--objects" => a.objects = it.next().and_then(|v| v.parse().ok()).expect("--objects N"),
            "--density" => a.density = it.next().and_then(|v| v.parse().ok()).expect("--density D"),
            "--page" => a.page = it.next().and_then(|v| v.parse().ok()).expect("--page P"),
            "--big" => a.big = it.next().and_then(|v| v.parse().ok()).expect("--big K"),
            "--unwrap" => a.unwrap = true,
            "--latency" => a.latency = it.next().and_then(|v| v.parse().ok()).expect("--latency N"),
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
    if args.objects > 0 {
        scene(&args);
        return;
    }
    if args.unwrap {
        unwrap_table(&args);
        return;
    }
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

/// The `--objects` mode: a level-sized scene through the blocking bake and the
/// stepped job.
fn scene(args: &Args) {
    let objects = fixture::props(args.objects, args.big, 1);
    let opts = SceneBakeOptions {
        unwrap_resolution: 0,
        texels_per_unit: args.density,
        page_size: args.page,
        ..Default::default()
    };
    println!(
        "lightbake cpu bench, scene: {} props + {} big planes, {} texels/unit, {} pages, {} thread(s)\n",
        args.objects,
        args.big,
        args.density,
        args.page,
        viewport_lib_lightbake::threads()
    );

    // Unwrap, as bake_scene does, and look at what came out.
    let jobs: Vec<_> = objects
        .iter()
        .map(|o| {
            (
                UnwrapInput {
                    positions: &o.mesh.positions,
                    normals: Some(&o.mesh.normals),
                    indices: &o.mesh.indices,
                },
                UnwrapOptions {
                    resolution: opts.unwrap_resolution,
                    texels_per_unit: opts.texels_per_unit,
                    padding: opts.padding,
                    ..Default::default()
                },
            )
        })
        .collect();
    let t = Instant::now();
    let uns: Vec<_> = unwrap_many(&jobs)
        .into_iter()
        .map(|r| r.expect("unwrap"))
        .collect();
    let t_unwrap = t.elapsed();
    let texels: u64 = uns
        .iter()
        .map(|u| u64::from(u.width) * u64::from(u.height))
        .sum();
    let largest = uns.iter().map(|u| u.width.max(u.height)).max().unwrap_or(0);
    let multi = uns.iter().filter(|u| u.atlas_count > 1).count();
    let over = uns
        .iter()
        .filter(|u| u.width > args.page || u.height > args.page)
        .count();
    println!(
        "unwrap: {:.2} s for {} objects; object atlases {:.1} Mtexel, largest {} texels",
        t_unwrap.as_secs_f64(),
        uns.len(),
        texels as f64 / 1e6,
        largest
    );
    if multi > 0 || over > 0 {
        println!(
            "  warning: {multi} object(s) spill onto several unwrap pages and {over} are larger than a \
             page; the scene bake does not support either yet, so their lightmaps are wrong"
        );
    }

    let prepared: Vec<PreparedObject> = objects
        .iter()
        .zip(&uns)
        .map(|(o, u)| PreparedObject {
            positions: &u.positions,
            normals: &u.normals,
            uv1: &u.uv1,
            indices: &u.indices,
            width: u.width,
            height: u.height,
            model: o.model,
        })
        .collect();

    // Blocking: the orchestrator over the stand-in passes.
    let mut passes = fixture::CpuPasses::new(1);
    let t = Instant::now();
    let mut first_baked = None;
    let blocking = bake_scene_prepared_with_progress(&prepared, &mut passes, &opts, &mut |p| {
        if p.stage == BakeStage::Baked && first_baked.is_none() {
            first_baked = Some(t.elapsed());
        }
        BakeControl::Continue
    })
    .expect("not cancelled");
    let wall = t.elapsed();
    let bytes = blocking.radiance.len() * 4;
    // Keep a checksum, not the atlas, so the stepped run's peak memory is its own.
    let blocking_sum = checksum(&blocking.radiance);
    let layers = (blocking.layers, blocking.page_size);
    drop(blocking);
    println!(
        "blocking bake: {:.2} s wall ({:.2} s in stand-in passes); {} page(s) of {}, result {:.0} MB",
        wall.as_secs_f64(),
        passes.pass_time.as_secs_f64(),
        layers.0,
        layers.1,
        bytes as f64 / 1e6
    );

    // Stepped: the job, with passes that hand results over after a few polls.
    let mut passes = fixture::PolledPasses::new(1, args.latency);
    let t = Instant::now();
    let mut job = SceneBakeJob::new(&prepared, &opts);
    let (mut steps, mut in_flight) = (0u64, 0usize);
    let stepped = loop {
        steps += 1;
        if let Some(done) = job.step(&mut passes) {
            break done;
        }
        in_flight = in_flight.max(job.objects_traced() - job.objects_baked());
    };
    let wall = t.elapsed();
    println!(
        "stepped job: {:.2} s wall ({:.2} s in stand-in passes), {} steps, at most {} cleanups in flight; \
         same atlas as blocking: {}",
        wall.as_secs_f64(),
        passes.inner.pass_time.as_secs_f64(),
        steps,
        in_flight,
        checksum(&stepped.radiance) == blocking_sum
    );
    println!(
        "\npeak memory and CPU time: run the executable under /usr/bin/time -l (macOS) or -v (Linux)"
    );
}

/// FNV-1a over the bit patterns, to compare two atlases without keeping both.
/// Unwrap every mesh of the unwrap test set under each option set and print the
/// time (fastest of `--repeat`) and the comparison metrics, for the native
/// unwrap and, when built with `xatlas-oracle`, for xatlas.
fn unwrap_table(args: &Args) {
    type Unwrap = fn(&UnwrapInput, &UnwrapOptions) -> Result<UnwrapResult, UnwrapError>;
    let paths: Vec<(&str, Unwrap)> = vec![
        ("native", viewport_lib_lightbake::unwrap_native),
        #[cfg(feature = "xatlas-oracle")]
        ("xatlas", viewport_lib_lightbake::unwrap_xatlas),
    ];
    println!(
        "unwrap test set, {} thread(s), fastest of {} run(s)\n",
        viewport_lib_lightbake::threads(),
        args.repeat
    );
    println!(
        "{:<14} {:<17} {:<6} {:>8} {} viol",
        "mesh",
        "options",
        "path",
        "ms",
        unwrap_check::ROW_HEADER
    );
    let mut totals = vec![Duration::ZERO; paths.len()];
    for case in unwrap_check::cases() {
        for (label, opts) in unwrap_check::option_sets(&case) {
            for (k, (name, unwrap)) in paths.iter().enumerate() {
                let (t, r) = best(args.repeat, || unwrap(&case.input(), &opts));
                totals[k] += t;
                match r {
                    Ok(r) => {
                        let report = unwrap_check::check(&case, &opts, &r);
                        println!(
                            "{:<14} {:<17} {:<6} {:>8.2} {} {}",
                            case.name,
                            label,
                            name,
                            ms(t),
                            unwrap_check::row(&report.metrics),
                            report.violations.len()
                        );
                    }
                    Err(e) => println!("{:<14} {:<17} {:<6} failed: {e}", case.name, label, name),
                }
            }
        }
    }
    println!();
    for ((name, _), t) in paths.iter().zip(totals) {
        println!("{name}: total {:.1} ms", ms(t));
    }
}

fn checksum(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
        (h ^ u64::from(x.to_bits())).wrapping_mul(0x0100_0000_01b3)
    })
}
