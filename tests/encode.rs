use viewport_lib_lightbake::encode::{
    Encoding, encode, encode_dominant_direction, encode_non_directional,
};
use viewport_lib_io::LightmapEncoding;

#[test]
fn non_directional_wraps_the_radiance() {
    let radiance = vec![[1.0, 0.5, 0.25, 1.0], [0.0, 0.0, 0.0, 0.0]];
    let lm = encode_non_directional(2, 1, &radiance);
    assert_eq!(lm.width, 2);
    assert_eq!(lm.height, 1);
    assert!(lm.is_well_formed());
    assert!(lm.direction().is_none());
    match &lm.encoding {
        LightmapEncoding::NonDirectional { radiance: r } => assert_eq!(r, &radiance),
        _ => panic!("expected NonDirectional"),
    }
}

#[test]
fn dominant_direction_normalises_and_scores_directionality() {
    // Three texels: fully directional, ambient (no direction), and empty.
    let radiance = vec![
        [1.0, 1.0, 1.0, 1.0], // luminance 1.0
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0], // empty
    ];
    // Raw weighted-direction vectors: length 1.0 along +Z, ~0, and unused.
    let direction = vec![
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ];
    let normals = vec![[0.0, 1.0, 0.0, 0.0]; 3];

    let lm = encode_dominant_direction(3, 1, &radiance, &direction, &normals);
    assert!(lm.is_well_formed());
    let dir = lm.direction().expect("has direction");

    // Fully directional: unit +Z, directionality ~1.
    let d0 = dir[0];
    assert!((d0[0]).abs() < 1e-5 && (d0[1]).abs() < 1e-5 && (d0[2] - 1.0).abs() < 1e-5);
    assert!(
        (d0[3] - 1.0).abs() < 1e-4,
        "directionality should be ~1: {}",
        d0[3]
    );

    // Ambient: falls back to the surface normal, directionality 0.
    let d1 = dir[1];
    assert!(
        (d1[1] - 1.0).abs() < 1e-5,
        "should fall back to the +Y normal: {d1:?}"
    );
    assert!(d1[3].abs() < 1e-5, "directionality should be 0: {}", d1[3]);

    // Empty texel: sentinel with zero directionality.
    assert_eq!(dir[2][3], 0.0);
}

#[test]
fn encode_falls_back_when_direction_is_missing() {
    let radiance = vec![[1.0, 1.0, 1.0, 1.0]];
    let normals = vec![[0.0, 0.0, 1.0, 0.0]];
    let lm = encode(1, 1, &radiance, None, &normals, Encoding::DominantDirection);
    assert!(matches!(
        lm.encoding,
        LightmapEncoding::NonDirectional { .. }
    ));
}

#[test]
fn encode_dispatches_to_the_directional_basis() {
    let radiance = vec![[1.0, 1.0, 1.0, 1.0]];
    let direction = vec![[0.0, 0.0, 1.0, 1.0]];
    let normals = vec![[0.0, 0.0, 1.0, 0.0]];
    let lm = encode(
        1,
        1,
        &radiance,
        Some(&direction),
        &normals,
        Encoding::DominantDirection,
    );
    assert!(matches!(
        lm.encoding,
        LightmapEncoding::DominantDirection { .. }
    ));
}
