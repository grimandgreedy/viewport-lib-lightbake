//! Encode a per-texel radiance bake into a stored lightmap basis.
//!
//! The bake produces incident radiance per texel, and optionally a dominant
//! incoming-light direction. Encoding turns that into a [`LightmapData`] a
//! renderer can sample. Two bases are implemented:
//!
//! - [`encode_non_directional`]: the radiance atlas as-is. Cheapest; normals do
//!   not respond to the baked light.
//! - [`encode_dominant_direction`]: radiance plus a per-texel dominant direction
//!   and directionality, so normal mapping responds to where the baked light
//!   came from.
//!
//! The [`Encoding`] enum selects a basis through [`encode`]. Richer bases
//! (spherical gaussians, SH-L1) slot in as new variants and new functions
//! without changing the solve or this module's callers.

use viewport_lib_io::{LightmapData, LightmapEncoding};

/// Which lightmap basis to store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// One radiance value per texel (see [`encode_non_directional`]).
    NonDirectional,
    /// Radiance plus a dominant direction per texel (see
    /// [`encode_dominant_direction`]).
    DominantDirection,
}

/// Encode a bake into `encoding`.
///
/// `radiance` is the baked atlas (`rgb` + coverage in `w`). `direction` is the
/// bake's raw dominant-direction atlas (the luminance-weighted mean incoming
/// direction in `xyz`); it is required for [`Encoding::DominantDirection`] and
/// ignored otherwise. `normals` is the per-texel world normal, used as the
/// fallback direction where a texel received no clearly directional light.
///
/// Requesting [`Encoding::DominantDirection`] without a `direction` atlas falls
/// back to [`Encoding::NonDirectional`], since the directional data does not
/// exist to encode.
pub fn encode(
    width: u32,
    height: u32,
    radiance: &[[f32; 4]],
    direction: Option<&[[f32; 4]]>,
    normals: &[[f32; 4]],
    encoding: Encoding,
) -> LightmapData {
    match (encoding, direction) {
        (Encoding::DominantDirection, Some(dir)) => {
            encode_dominant_direction(width, height, radiance, dir, normals)
        }
        _ => encode_non_directional(width, height, radiance),
    }
}

/// Store the radiance atlas directly.
pub fn encode_non_directional(width: u32, height: u32, radiance: &[[f32; 4]]) -> LightmapData {
    LightmapData {
        width,
        height,
        encoding: LightmapEncoding::NonDirectional {
            radiance: radiance.to_vec(),
        },
    }
}

/// Store radiance plus a per-texel dominant direction and directionality.
///
/// For each covered texel the raw weighted-direction vector is normalised into a
/// unit dominant direction, and its length relative to the texel's luminance
/// gives a directionality in `[0, 1]` (`0` = evenly lit from all sides, `1` =
/// lit from one direction). Where a texel has no directional signal the surface
/// normal is used with directionality `0`. Empty texels store `[0, 0, 1, 0]`.
///
/// `direction` is the bake's raw dominant-direction atlas; `normals` is the
/// per-texel world normal.
pub fn encode_dominant_direction(
    width: u32,
    height: u32,
    radiance: &[[f32; 4]],
    direction: &[[f32; 4]],
    normals: &[[f32; 4]],
) -> LightmapData {
    let n = (width as usize) * (height as usize);
    if radiance.len() != n || direction.len() != n || normals.len() != n {
        return encode_non_directional(width, height, radiance);
    }
    let mut dir_out = vec![[0.0f32, 0.0, 1.0, 0.0]; n];
    for i in 0..n {
        if radiance[i][3] <= 0.5 {
            continue;
        }
        let dvec = [direction[i][0], direction[i][1], direction[i][2]];
        let dlen = (dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]).sqrt();
        let unit = if dlen > 1e-8 {
            [dvec[0] / dlen, dvec[1] / dlen, dvec[2] / dlen]
        } else {
            fallback_normal(normals[i])
        };
        let lum = luminance([radiance[i][0], radiance[i][1], radiance[i][2]]);
        let directionality = (dlen / lum.max(1e-6)).clamp(0.0, 1.0);
        dir_out[i] = [unit[0], unit[1], unit[2], directionality];
    }
    LightmapData {
        width,
        height,
        encoding: LightmapEncoding::DominantDirection {
            radiance: radiance.to_vec(),
            direction: dir_out,
        },
    }
}

fn fallback_normal(n: [f32; 4]) -> [f32; 3] {
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len > 1e-8 {
        [n[0] / len, n[1] / len, n[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}
