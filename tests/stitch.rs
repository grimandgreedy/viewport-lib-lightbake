//! Seam stitching reduces the cross-chart discontinuity, works across a periodic
//! wrap (coincident positions, distinct vertices), and leaves a single-chart
//! atlas untouched.

use viewport_lib_lightbake::stitch::{StitchGeometry, StitchParams, stitch};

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
    let positions = vec![[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let uv1 = vec![a_top, a_bot, b_top, b_bot];
    let indices = vec![0u32, 1, 1, 2, 3, 3];

    (atlas, w, h, Geom { positions, uv1, indices })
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
        &StitchGeometry { positions: &g.positions, uv1: &g.uv1, indices: &g.indices },
        &StitchParams::default(),
    );
    let after = seam_gap(&out, w);
    println!("seam gap before={before:.4} after={after:.4}");
    assert!(before > 0.5, "test setup should have a large seam gap");
    assert!(after < before * 0.5, "stitch should at least halve the seam gap, got {after}");
    for (i, px) in out.iter().enumerate() {
        assert_eq!(px[3], atlas[i][3], "coverage must be preserved at texel {i}");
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
        &StitchGeometry { positions: &g.positions, uv1: &g.uv1, indices: &g.indices },
        &StitchParams::default(),
    );
    let after = seam_gap(&out, w);
    println!("wrap seam gap before={before:.4} after={after:.4}");
    assert!(after < before * 0.5, "wrap seam should be stitched, got {after}");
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
        &StitchGeometry { positions: &positions, uv1: &uv1, indices: &indices },
        &StitchParams::default(),
    );
    assert_eq!(out, atlas);
}
