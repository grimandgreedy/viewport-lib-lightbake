use viewport_lib_lightbake::{UnwrapError, UnwrapInput, UnwrapOptions, unwrap, unwrap_many};

/// Axis-aligned unit cube centred at the origin: 8 shared corners, 12 triangles.
fn cube() -> (Vec<[f32; 3]>, Vec<u32>) {
    let p = vec![
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let i = vec![
        0, 2, 1, 0, 3, 2, // -Z
        4, 5, 6, 4, 6, 7, // +Z
        0, 1, 5, 0, 5, 4, // -Y
        3, 7, 6, 3, 6, 2, // +Y
        0, 4, 7, 0, 7, 3, // -X
        1, 2, 6, 1, 6, 5, // +X
    ];
    (p, i)
}

fn in_unit(uv: [f32; 2]) -> bool {
    (-1e-4..=1.0 + 1e-4).contains(&uv[0]) && (-1e-4..=1.0 + 1e-4).contains(&uv[1])
}

#[test]
fn quad_unwrap_produces_normalized_uvs() {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let indices = [0u32, 1, 2, 0, 2, 3];
    let input = UnwrapInput {
        positions: &positions,
        normals: None,
        indices: &indices,
    };
    let r = unwrap(&input, &UnwrapOptions::default()).unwrap();

    assert!(r.width > 0 && r.height > 0);
    assert_eq!(r.atlas_count, 1, "a flat quad should pack into one page");
    assert!(r.chart_count >= 1);
    assert_eq!(r.uv1.len(), r.positions.len());
    assert_eq!(r.normals.len(), r.positions.len());
    assert_eq!(r.atlas_index.len(), r.positions.len());
    assert_eq!(r.xref.len(), r.positions.len());
    assert_eq!(r.indices.len(), indices.len());
    for &uv in &r.uv1 {
        assert!(in_unit(uv), "uv {uv:?} outside [0,1]");
    }
    for &a in &r.atlas_index {
        assert_eq!(a, 0);
    }
}

#[test]
fn cube_unwrap_reindexes_and_stays_valid() {
    let (positions, indices) = cube();
    let input = UnwrapInput {
        positions: &positions,
        normals: None,
        indices: &indices,
    };
    let r = unwrap(&input, &UnwrapOptions::default()).unwrap();

    // Seams split the 8 shared corners, so the output carries more vertices.
    assert!(
        r.positions.len() >= positions.len(),
        "expected seam-split vertices, got {}",
        r.positions.len()
    );
    assert_eq!(r.indices.len(), indices.len());
    for &i in &r.indices {
        assert!((i as usize) < r.positions.len(), "index {i} out of range");
    }
    for &uv in &r.uv1 {
        assert!(in_unit(uv), "uv {uv:?} outside [0,1]");
    }
}

#[test]
fn xref_gathers_positions_from_input() {
    let (positions, indices) = cube();
    let input = UnwrapInput {
        positions: &positions,
        normals: None,
        indices: &indices,
    };
    let r = unwrap(&input, &UnwrapOptions::default()).unwrap();

    for (out_i, &src) in r.xref.iter().enumerate() {
        assert!((src as usize) < positions.len(), "xref {src} out of range");
        assert_eq!(
            r.positions[out_i], positions[src as usize],
            "output vertex {out_i} does not match its xref source"
        );
    }
}

#[test]
fn computes_unit_normals_when_absent() {
    let (positions, indices) = cube();
    let input = UnwrapInput {
        positions: &positions,
        normals: None,
        indices: &indices,
    };
    let r = unwrap(&input, &UnwrapOptions::default()).unwrap();

    assert_eq!(r.normals.len(), r.positions.len());
    for n in &r.normals {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-3, "normal {n:?} not unit length");
    }
}

#[test]
fn carries_input_normals_through_xref() {
    let (positions, indices) = cube();
    // Distinct per-vertex normals so the gather is unambiguous.
    let normals: Vec<[f32; 3]> = positions
        .iter()
        .map(|p| {
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            [p[0] / len, p[1] / len, p[2] / len]
        })
        .collect();
    let input = UnwrapInput {
        positions: &positions,
        normals: Some(&normals),
        indices: &indices,
    };
    let r = unwrap(&input, &UnwrapOptions::default()).unwrap();

    for (out_i, &src) in r.xref.iter().enumerate() {
        assert_eq!(
            r.normals[out_i], normals[src as usize],
            "normal for output vertex {out_i} was not carried from its xref source"
        );
    }
}

#[test]
fn texels_per_unit_scales_the_atlas() {
    let (positions, indices) = cube();
    let input = UnwrapInput {
        positions: &positions,
        normals: None,
        indices: &indices,
    };
    let at = |tpu: f32| {
        let opts = UnwrapOptions {
            texels_per_unit: tpu,
            ..Default::default()
        };
        let r = unwrap(&input, &opts).unwrap();
        (r.width * r.height, r.atlas_count)
    };
    let (small, small_pages) = at(16.0);
    let (large, _) = at(64.0);
    assert!(
        large > small,
        "denser texels_per_unit should grow the atlas: {small} -> {large}"
    );
    assert_eq!(small_pages, 1, "a unit cube at 16 tpu should fit one page");
}

#[test]
fn rejects_bad_input() {
    let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    let empty = UnwrapInput {
        positions: &positions,
        normals: None,
        indices: &[],
    };
    assert!(matches!(
        unwrap(&empty, &UnwrapOptions::default()),
        Err(UnwrapError::EmptyMesh)
    ));

    let ragged = UnwrapInput {
        positions: &positions,
        normals: None,
        indices: &[0, 1],
    };
    assert!(matches!(
        unwrap(&ragged, &UnwrapOptions::default()),
        Err(UnwrapError::IndicesNotTriangles)
    ));

    let oob = UnwrapInput {
        positions: &positions,
        normals: None,
        indices: &[0, 1, 9],
    };
    assert!(matches!(
        unwrap(&oob, &UnwrapOptions::default()),
        Err(UnwrapError::IndexOutOfRange)
    ));

    let short_normals = [[0.0, 0.0, 1.0]];
    let bad_normals = UnwrapInput {
        positions: &positions,
        normals: Some(&short_normals),
        indices: &[0, 1, 2],
    };
    assert!(matches!(
        unwrap(&bad_normals, &UnwrapOptions::default()),
        Err(UnwrapError::NormalCountMismatch)
    ));
}

#[test]
fn unwrap_many_matches_unwrap_in_order() {
    let (cp, ci) = cube();
    let quad_p = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let quad_i = [0u32, 1, 2, 0, 2, 3];
    let opts = UnwrapOptions {
        resolution: 64,
        ..Default::default()
    };
    let jobs = [
        (
            UnwrapInput {
                positions: &cp,
                normals: None,
                indices: &ci,
            },
            opts,
        ),
        (
            UnwrapInput {
                positions: &quad_p,
                normals: None,
                indices: &quad_i,
            },
            opts,
        ),
        (
            UnwrapInput {
                positions: &cp,
                normals: None,
                indices: &ci,
            },
            opts,
        ),
    ];
    let many = unwrap_many(&jobs);
    assert_eq!(many.len(), jobs.len());
    for ((input, o), got) in jobs.iter().zip(many) {
        let want = unwrap(input, o).unwrap();
        let got = got.unwrap();
        assert_eq!(got.uv1, want.uv1);
        assert_eq!(got.indices, want.indices);
        assert_eq!((got.width, got.height), (want.width, want.height));
    }
}
