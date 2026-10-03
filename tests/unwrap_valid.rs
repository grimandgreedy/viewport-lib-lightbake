//! Every test mesh, under every option set, unwraps to a valid atlas: no lost
//! or moved triangle, no UV outside the atlas, no overlap, the gutter kept, no
//! flipped triangle. Run with `--nocapture` for the metrics table. Also checks
//! that results do not depend on the thread count and that triangles left out
//! of the atlas get no texels in a bake.

#[path = "support/fixture.rs"]
mod fixture;
#[path = "support/unwrap_check.rs"]
mod unwrap_check;

use viewport_lib_lightbake::{
    PreparedObject, SceneBakeOptions, UnwrapError, UnwrapInput, UnwrapOptions, UnwrapResult,
    bake_scene_prepared, unwrap, unwrap_ignoring,
};

type Unwrap = fn(&UnwrapInput, &UnwrapOptions) -> Result<UnwrapResult, UnwrapError>;

#[test]
fn every_case_unwraps_validly() {
    check_all(unwrap);
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let cases = unwrap_check::cases();
    for case in cases
        .iter()
        .filter(|c| ["torus 48", "fine torus", "spiral ramp", "cube split"].contains(&c.name))
    {
        for (_, opts) in unwrap_check::option_sets(case) {
            viewport_lib_lightbake::set_threads(1);
            let one = unwrap(&case.input(), &opts).unwrap();
            viewport_lib_lightbake::set_threads(0);
            let many = unwrap(&case.input(), &opts).unwrap();
            assert_eq!(one.uv1, many.uv1, "{}", case.name);
            assert_eq!(one.indices, many.indices, "{}", case.name);
            assert_eq!(one.xref, many.xref, "{}", case.name);
            assert_eq!(
                (one.width, one.height, one.atlas_count),
                (many.width, many.height, many.atlas_count)
            );
        }
    }
}

fn check_all(unwrap: Unwrap) {
    let mut failures = Vec::new();
    println!(
        "{:<14} {:<17} {}",
        "mesh",
        "options",
        unwrap_check::ROW_HEADER
    );
    for case in unwrap_check::cases() {
        for (label, opts) in unwrap_check::option_sets(&case) {
            let r = match unwrap(&case.input(), &opts) {
                Ok(r) => r,
                Err(e) => {
                    failures.push(format!("{} / {label}: {e}", case.name));
                    continue;
                }
            };
            let report = unwrap_check::check(&case, &opts, &r);
            println!(
                "{:<14} {:<17} {}",
                case.name,
                label,
                unwrap_check::row(&report.metrics)
            );
            if !report.violations.is_empty() {
                failures.push(format!(
                    "{} / {label}: {}",
                    case.name,
                    report.violations.join("; ")
                ));
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
fn left_out_triangles_get_no_texels_in_a_scene_bake() {
    let mesh = fixture::grid_plane(4.0, 4.0, 8);
    let ignored: Vec<bool> = mesh
        .indices
        .chunks_exact(3)
        .map(|t| {
            t.iter()
                .map(|&i| mesh.positions[i as usize][0])
                .sum::<f32>()
                < 0.0
        })
        .collect();
    let input = UnwrapInput {
        positions: &mesh.positions,
        normals: Some(&mesh.normals),
        indices: &mesh.indices,
    };
    let opts = UnwrapOptions {
        resolution: 64,
        padding: 2,
        ..Default::default()
    };
    let r = unwrap_ignoring(&input, &opts, &ignored).unwrap();
    let case = unwrap_check::Case {
        name: "half grid",
        positions: mesh.positions.clone(),
        normals: Some(mesh.normals.clone()),
        indices: mesh.indices.clone(),
    };
    unwrap_check::check(&case, &opts, &r).assert_valid("half grid");

    // Every texel the G-buffer covers belongs to the kept half.
    let geom = viewport_lib_lightbake::BakeGeometry {
        positions: &r.positions,
        normals: &r.normals,
        uv1: &r.uv1,
        indices: &r.indices,
        model: fixture::IDENTITY,
    };
    let gbuf = fixture::rasterise(&geom, r.width, r.height);
    let covered: Vec<&[f32; 4]> = gbuf.world_pos.iter().filter(|p| p[3] > 0.5).collect();
    assert!(!covered.is_empty());
    assert!(
        covered.iter().all(|p| p[0] >= -1e-3),
        "a left-out texel was baked"
    );

    // And the prepared scene bake runs through it.
    let object = PreparedObject {
        positions: &r.positions,
        normals: &r.normals,
        uv1: &r.uv1,
        indices: &r.indices,
        width: r.width,
        height: r.height,
        model: fixture::IDENTITY,
    };
    let bake = bake_scene_prepared(
        &[object],
        &mut fixture::CpuPasses::new(1),
        &SceneBakeOptions::default(),
    );
    assert_eq!(bake.placements.len(), 1);
}
