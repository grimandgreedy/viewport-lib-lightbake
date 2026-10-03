//! Offline lightmap bake tools for viewport-lib.
//!
//! A lightmap bake needs each surface to have a unique, non-overlapping UV set
//! (UV1) so every point on the surface maps to its own atlas texel. Art UVs
//! (UV0) tile and overlap, so they cannot store per-point lighting. [`unwrap`]
//! produces UV1: it runs xatlas over a mesh, cutting it into charts, packing
//! them into an atlas, and handing back a re-indexed mesh whose
//! [`UnwrapResult::uv1`] is unique across the whole surface.
//!
//! The result feeds a texel G-buffer pass (viewport-lib's `bake` feature),
//! which rasterises the unwrapped mesh into atlas space to record the world
//! position and normal behind every texel; a GI solve then shoots rays from
//! those points and stores radiance back into the atlas.
//!
//! ```no_run
//! use viewport_lib_lightbake::{unwrap, UnwrapInput, UnwrapOptions};
//!
//! let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
//! let indices = [0u32, 1, 2, 0, 2, 3];
//! let input = UnwrapInput { positions: &positions, normals: None, indices: &indices };
//! let atlas = unwrap(&input, &UnwrapOptions::default()).unwrap();
//! // atlas.positions / atlas.normals / atlas.uv1 / atlas.indices feed a texel
//! // G-buffer pass at atlas.width x atlas.height.
//! ```
//!
//! After the GPU solve, [`denoise`] cleans the noisy atlas (guided denoise plus
//! chart-edge dilation) and [`encode`] packs it into a neutral
//! [`viewport_lib_io::LightmapData`] a renderer can sample. The full offline
//! pipeline is: [`unwrap`] -> texel G-buffer -> GI solve -> [`denoise::clean`]
//! -> [`encode::encode`].
//!
//! This crate is CPU-only. Unwrap depends on xatlas; the GPU texel pass and GI
//! solve live in viewport-lib.

pub mod denoise;
pub mod encode;
pub mod pack;
mod par;
pub mod scene;
pub mod stitch;
mod unwrap;

pub use encode::Encoding;
pub use pack::{SceneAtlasItem, SceneAtlasLayout, ScenePlacement, pack_scene_atlas};
pub use par::{set_threads, threads};
pub use scene::{
    BakeControl, BakeGeometry, BakeProgress, BakeStage, BakedObject, GiBake, PreparedObject,
    PreparedSceneBake, SceneBake, SceneBakeJob, SceneBakeJobPasses, SceneBakeObject,
    SceneBakeOptions, SceneBakePasses, TexelGbuffer, bake_scene, bake_scene_prepared,
    bake_scene_prepared_with_progress, bake_scene_with_progress, rebake_scene_prepared,
    rebake_scene_prepared_with_progress,
};
#[doc(hidden)]
pub use unwrap::unwrap_native;
#[cfg(feature = "xatlas-oracle")]
#[doc(hidden)]
pub use unwrap::unwrap_xatlas;
pub use unwrap::{UnwrapError, UnwrapInput, UnwrapOptions, UnwrapResult, unwrap, unwrap_many};
