//! Every test mesh, under every option set, unwraps to a valid atlas: no lost
//! or moved triangle, no UV outside the atlas, no overlap, the gutter kept, no
//! flipped triangle. Run with `--nocapture` for the metrics table.

#[path = "support/fixture.rs"]
mod fixture;
#[path = "support/unwrap_check.rs"]
mod unwrap_check;

use viewport_lib_lightbake::{
    UnwrapError, UnwrapInput, UnwrapOptions, UnwrapResult, unwrap_native,
};

type Unwrap = fn(&UnwrapInput, &UnwrapOptions) -> Result<UnwrapResult, UnwrapError>;

#[test]
fn native_unwraps_every_case_validly() {
    check_all(unwrap_native);
}

#[cfg(feature = "xatlas-oracle")]
#[test]
fn xatlas_unwraps_every_case_validly() {
    check_all(viewport_lib_lightbake::unwrap_xatlas);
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
            let one = unwrap_native(&case.input(), &opts).unwrap();
            viewport_lib_lightbake::set_threads(0);
            let many = unwrap_native(&case.input(), &opts).unwrap();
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
