//! Seam stitching reduces the cross-chart discontinuity, works across a periodic
//! wrap (coincident positions, distinct vertices), leaves a single-chart atlas
//! untouched, and on a realistic unwrap lands close to the converged solve.

#[path = "support/fixture.rs"]
mod fixture;

use viewport_lib_lightbake::BakeGeometry;
use viewport_lib_lightbake::stitch::{StitchGeometry, StitchParams, stitch, stitch_with_stats};

struct Geom {
    positions: Vec<[f32; 3]>,
    uv1: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

/// Two separate 8x8 charts in one atlas (cols 1..9 and 12..20, rows 1..9) baked
/// at `va` and `vb`, representing the two sides of one shared surface edge. The
/// shared edge is A's right column (col 8) meeting B's left column (col 12). The
/// two sides are given the *same* object-space positions so they weld.
fn two_charts(va: f32, vb: f32) -> (Vec<[f32; 4]>, u32, u32, Geom) {
    let (w, h) = (24u32, 12u32);
    let mut atlas = vec![[0.0, 0.0, 0.0, 0.0]; (w * h) as usize];
    let set = |atlas: &mut Vec<[f32; 4]>, x: u32, y: u32, v: f32| {
        atlas[(y * w + x) as usize] = [v, v, v, 1.0];
    };
    for y in 1..9 {
        for x in 1..9 {
            set(&mut atlas, x, y, va);
        }
        for x in 12..20 {
            set(&mut atlas, x, y, vb);
        }
    }

    let (uw, uh) = (w as f32, h as f32);
    let a_top = [8.5 / uw, 1.5 / uh];
    let a_bot = [8.5 / uw, 8.5 / uh];
    let b_top = [12.5 / uw, 1.5 / uh];
    let b_bot = [12.5 / uw, 8.5 / uh];

    // Vertices 0,1 = side A (top,bottom); 2,3 = side B (top,bottom). Sides share
    // world position (A-top == B-top, A-bot == B-bot) so they weld into one edge.
    let positions = vec![
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let uv1 = vec![a_top, a_bot, b_top, b_bot];
    let indices = vec![0u32, 1, 1, 2, 3, 3];

    (
        atlas,
        w,
        h,
        Geom {
            positions,
            uv1,
            indices,
        },
    )
}

fn seam_gap(atlas: &[[f32; 4]], w: u32) -> f32 {
    let mut s = 0.0f32;
    for y in 1..9u32 {
        let a = atlas[(y * w + 8) as usize][0];
        let b = atlas[(y * w + 12) as usize][0];
        s += (a - b).abs();
    }
    s / 8.0
}

#[test]
fn stitch_reduces_seam_gap() {
    let (atlas, w, h, g) = two_charts(0.2, 0.8);
    let before = seam_gap(&atlas, w);
    let out = stitch(
        &atlas,
        w,
        h,
        &StitchGeometry {
            positions: &g.positions,
            uv1: &g.uv1,
            indices: &g.indices,
            normals: None,
        },
        &StitchParams::default(),
    );
    let after = seam_gap(&out, w);
    println!("seam gap before={before:.4} after={after:.4}");
    assert!(before > 0.5, "test setup should have a large seam gap");
    assert!(
        after < before * 0.5,
        "stitch should at least halve the seam gap, got {after}"
    );
    for (i, px) in out.iter().enumerate() {
        assert_eq!(
            px[3], atlas[i][3],
            "coverage must be preserved at texel {i}"
        );
    }
}

#[test]
fn stitch_matches_across_a_periodic_wrap() {
    // The two sides carry DIFFERENT vertex ids (as a torus tube's wrap does), but
    // coincident positions, so position-welding still pairs them. This is exactly
    // the case an xref-keyed match would miss.
    let (atlas, w, h, mut g) = two_charts(0.3, 0.7);
    // Renumber side B's vertices to 4,5 (fresh ids) while keeping their positions.
    g.positions = vec![
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    g.uv1 = vec![
        [8.5 / w as f32, 1.5 / h as f32],
        [8.5 / w as f32, 8.5 / h as f32],
        [0.0, 0.0],
        [0.0, 0.0],
        [12.5 / w as f32, 1.5 / h as f32],
        [12.5 / w as f32, 8.5 / h as f32],
    ];
    g.indices = vec![0u32, 1, 1, 4, 5, 5];
    let before = seam_gap(&atlas, w);
    let out = stitch(
        &atlas,
        w,
        h,
        &StitchGeometry {
            positions: &g.positions,
            uv1: &g.uv1,
            indices: &g.indices,
            normals: None,
        },
        &StitchParams::default(),
    );
    let after = seam_gap(&out, w);
    println!("wrap seam gap before={before:.4} after={after:.4}");
    assert!(
        after < before * 0.5,
        "wrap seam should be stitched, got {after}"
    );
}

#[test]
fn single_chart_is_unchanged() {
    // No coincident positions across distinct UVs -> no seams -> identity.
    let (w, h) = (8u32, 8u32);
    let mut atlas = vec![[0.0, 0.0, 0.0, 0.0]; (w * h) as usize];
    for (i, px) in atlas.iter_mut().enumerate() {
        *px = [i as f32 * 0.01, 0.0, 0.0, 1.0];
    }
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
    let uv1 = vec![[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]];
    let indices = vec![0u32, 1, 2];
    let out = stitch(
        &atlas,
        w,
        h,
        &StitchGeometry {
            positions: &positions,
            uv1: &uv1,
            indices: &indices,
            normals: None,
        },
        &StitchParams::default(),
    );
    assert_eq!(out, atlas);
}

#[test]
fn a_triangle_collapsed_to_one_uv_is_not_a_seam() {
    // A chart plus a triangle on its edge whose corners all share one UV, as
    // the unwrap leaves degenerate and left-out triangles. The shared edge must
    // not tie the chart's edge to whatever texel that point lands on.
    let (w, h) = (8u32, 8u32);
    let mut atlas = vec![[0.0, 0.0, 0.0, 0.0]; (w * h) as usize];
    for (i, px) in atlas.iter_mut().enumerate() {
        *px = [i as f32 * 0.01, 0.0, 0.0, 1.0];
    }
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, -1.0, 0.0],
    ];
    let point = [4.5 / w as f32, 4.5 / h as f32];
    let uv1 = vec![[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], point, point, point];
    let indices = vec![0u32, 1, 2, 3, 4, 5];
    let geom = StitchGeometry {
        positions: &positions,
        uv1: &uv1,
        indices: &indices,
        normals: None,
    };
    let (out, stats) = stitch_with_stats(&atlas, w, h, &geom, &StitchParams::default());
    assert_eq!(stats.seam_rows, 0);
    assert_eq!(out, atlas);
}

#[test]
fn default_stitch_matches_a_converged_solve() {
    // An unwrapped torus with a per-chart gain, so every seam has a step.
    // The default parameters must land within 1% of what the same solve reaches
    // when run to convergence; this is the bound a faster stopping rule or solver
    // has to keep.
    let mesh = fixture::torus(1.9, 0.7, 48, 16);
    let un = fixture::unwrap_mesh(&mesh, 128);
    let gbuf = fixture::rasterise(
        &BakeGeometry {
            positions: &un.positions,
            normals: &un.normals,
            uv1: &un.uv1,
            indices: &un.indices,
            model: fixture::IDENTITY,
        },
        un.width,
        un.height,
    );
    let raw = fixture::to_rgba4(&fixture::synthetic_gi(&gbuf, 7).irradiance);
    let geom = StitchGeometry {
        positions: &un.positions,
        uv1: &un.uv1,
        indices: &un.indices,
        normals: None,
    };

    let converged_params = StitchParams {
        iterations: 5000,
        tolerance: 0.0,
        ..StitchParams::default()
    };
    let (reference, ref_stats) =
        stitch_with_stats(&raw, un.width, un.height, &geom, &converged_params);
    let (out, stats) =
        stitch_with_stats(&raw, un.width, un.height, &geom, &StitchParams::default());

    assert!(
        ref_stats.seam_rows > 0,
        "the torus unwrap should have seams"
    );
    for r in ref_stats.residual {
        assert!(r < 1e-4, "reference solve did not converge: {ref_stats:?}");
    }
    let correction = fixture::max_diff(&raw, &reference);
    let error = fixture::max_diff(&out, &reference);
    println!(
        "default {stats:?}\nreference {ref_stats:?}\ncorrection {correction:.4} error {error:.6}"
    );
    assert!(
        correction > 0.01,
        "the fixture should need a real correction, got {correction}"
    );
    assert!(
        error <= 0.01 * correction,
        "default stitch is {error} from the converged solve, more than 1% of the {correction} correction"
    );
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    // Stitch, denoise and dilate split their work into fixed blocks, so one
    // thread and many must give bit-identical atlases.
    use viewport_lib_lightbake::denoise::{DenoiseParams, denoise, dilate};
    let mesh = fixture::torus(1.9, 0.7, 48, 16);
    let un = fixture::unwrap_mesh(&mesh, 256);
    let gbuf = fixture::rasterise(
        &BakeGeometry {
            positions: &un.positions,
            normals: &un.normals,
            uv1: &un.uv1,
            indices: &un.indices,
            model: fixture::IDENTITY,
        },
        un.width,
        un.height,
    );
    let raw = fixture::to_rgba4(&fixture::synthetic_gi(&gbuf, 3).irradiance);
    let geom = StitchGeometry {
        positions: &un.positions,
        uv1: &un.uv1,
        indices: &un.indices,
        normals: None,
    };
    let run = |threads: usize| {
        viewport_lib_lightbake::set_threads(threads);
        let d = denoise(
            &raw,
            &gbuf.world_pos,
            &gbuf.world_normal,
            un.width,
            un.height,
            &DenoiseParams::default(),
        );
        let s = stitch(&d, un.width, un.height, &geom, &StitchParams::default());
        dilate(&s, un.width, un.height, 6)
    };
    let one = run(1);
    let many = run(0);
    viewport_lib_lightbake::set_threads(0);
    assert!(one == many, "results changed with the thread count");
}

/// The two charts of `two_charts`, but as real triangles: chart A lies in the
/// XY plane and chart B is folded up from their shared edge by `fold` radians.
fn folded(
    fold: f32,
) -> (
    Vec<[f32; 4]>,
    u32,
    u32,
    Vec<[f32; 3]>,
    Vec<[f32; 2]>,
    Vec<u32>,
) {
    let (atlas, w, h, g) = two_charts(1.0, 3.0);
    let (uw, uh) = (w as f32, h as f32);
    let (top, bot) = ([0.0, 1.0, 0.0], [0.0, 0.0, 0.0]);
    let apex_b = [0.6 * fold.cos(), 0.5, 0.6 * fold.sin()];
    let positions = vec![top, bot, [-0.6, 0.5, 0.0], top, bot, apex_b];
    let uv1 = vec![
        g.uv1[0],
        g.uv1[1],
        [4.5 / uw, 5.0 / uh],
        g.uv1[2],
        g.uv1[3],
        [16.5 / uw, 5.0 / uh],
    ];
    (atlas, w, h, positions, uv1, vec![0, 1, 2, 3, 5, 4])
}

fn stitched_gap(fold: f32, normals: Option<&[[f32; 3]]>) -> (f32, f32) {
    let (atlas, w, h, positions, uv1, indices) = folded(fold);
    let geom = StitchGeometry {
        positions: &positions,
        uv1: &uv1,
        indices: &indices,
        normals,
    };
    let out = stitch(&atlas, w, h, &geom, &StitchParams::default());
    (seam_gap(&atlas, w), seam_gap(&out, w))
}

#[test]
fn a_hard_crease_is_not_stitched() {
    let right_angle = std::f32::consts::FRAC_PI_2;
    // No normals: the faces meet at 90 degrees, past the crease angle.
    let (before, after) = stitched_gap(right_angle, None);
    assert_eq!(before, after, "a 90 degree edge keeps its step");
    // A shallow fold is a smooth seam.
    let (before, after) = stitched_gap(0.17, None);
    assert!(
        after < before * 0.5,
        "a 10 degree fold is stitched: {before} -> {after}"
    );
}

#[test]
fn shading_normals_decide_what_is_a_crease() {
    let fold = std::f32::consts::FRAC_PI_2;
    let up = [0.0, 0.0, 1.0];
    let side_b = [fold.sin(), 0.0, -fold.cos()];
    // Split normals across the edge: a hard edge, left alone.
    let split = [up, up, up, side_b, side_b, side_b];
    let (before, after) = stitched_gap(fold, Some(&split));
    assert_eq!(before, after);
    // One smooth normal shared across the edge still leaves a 90 degree
    // geometric edge alone: the faces are lit differently just inside it.
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let edge = [s, 0.0, s];
    let smooth = [edge, edge, up, edge, edge, side_b];
    let (before, after) = stitched_gap(fold, Some(&smooth));
    assert_eq!(before, after);
    // On a shallow fold with shared normals the seam is smooth and stitched.
    let shallow = 0.17f32;
    let b = [shallow.sin(), 0.0, shallow.cos()];
    let shared = [up, up, up, up, up, b];
    let (before, after) = stitched_gap(shallow, Some(&shared));
    assert!(
        after < before * 0.5,
        "a smooth seam is stitched: {before} -> {after}"
    );
}
