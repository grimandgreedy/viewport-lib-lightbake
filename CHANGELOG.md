# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `scene`: `SceneBakeJob`, a prepared scene bake advanced a step at a time so an
  application keeps drawing while it bakes. Its GPU passes come through the new
  `SceneBakeJobPasses` trait, which starts each pass and then polls it;
  `step(&mut passes)` moves the bake on as far as it goes without waiting and
  returns the packed atlas once. Each object's CPU cleanup runs on a thread of
  its own while the next object's GPU passes run. The result is the one
  `bake_scene_prepared` gives, which is now built on the job; its `Baked`
  reports still arrive in object order.
- `scene`: incremental re-bake (`rebake_scene_prepared`,
  `rebake_scene_prepared_with_progress`). Given a prior `PreparedSceneBake` and
  the same objects, re-solve only the objects named in `changed` and blit their
  new radiance into their existing atlas rectangles. The packing is not re-run,
  so placements, page size, and layer count are unchanged and every unchanged
  object keeps its pixels; `set_scene_lightmap` arguments stay valid. Progress
  and cancellation match the full bake.
- `stitch`: `stitch_with_stats` returns a `StitchStats` alongside the stitched
  atlas: the number of unknowns and seam rows in the solve, and the iterations
  run and final relative residual per colour channel.
- Benches: `cargo bench --bench cpu` times every CPU stage on meshes like the
  viewport-lib showcase's, with no GPU. `cargo bench --features gpu-bench
  --bench showcase` replays the showcase's bake on a real device and splits its
  wall time into GPU passes and each CPU stage.
- `set_threads` / `threads`: cap the threads the CPU stages use (`0`, the
  default, uses every core; `1` keeps everything on the calling thread).
- `unwrap_many`: unwrap several meshes at once, one per thread, results in
  input order. The batch takes about as long as its slowest mesh.
- The `cpu` bench's `--objects N` mode bakes a level-sized scene of small props
  (and optional large planes) through the blocking bake and the stepped job.
- The `showcase` bench's `--quality` mode measures a bake's error against a
  high-sample reference for a range of sample counts and denoise pass counts.

### Changed
- `stitch` is about 4x faster. The solve stops once each channel's residual has
  fallen to `StitchParams::tolerance` of its start (new field, default `3e-5`)
  instead of running to float precision, and solves all three channels in one
  pass. Results stay within 0.25% of the fully converged solve; set `tolerance`
  to `0.0` for the old behaviour. `StitchParams` gained a field, so struct
  literals need `..Default::default()`.
- `denoise`, `dilate` and `stitch` run in parallel across all cores by default
  (see `set_threads`), using scoped `std` threads. Work is split into fixed
  blocks, so results are bit-identical for any thread count. On wasm without
  thread support they always run on the calling thread. In the
  viewport-lib showcase bake this cuts CPU cleanup from 1.5 s to 0.35 s.

- `bake_scene` unwraps its objects in parallel. `BakeStage::Unwrapped`
  reports still arrive on the calling thread, one per object, but can now come
  out of object order.

### Fixed
- `stitch` results no longer vary slightly from run to run: seam edges were
  visited in hash-map order, which changed the order the seam terms were
  summed in.

## [0.1.0] - 2026-08-10

Initial release. Offline lightmap bake tools for viewport-lib: the CPU-side steps
around a bake (UV1 unwrap, denoise, seam stitch, encode), plus scene bake
orchestration that drives viewport-lib's GPU texel G-buffer and GI solve.

### Added
- `unwrap`: xatlas-backed UV1 unwrap (`UnwrapInput`, `UnwrapOptions`,
  `UnwrapResult`). Returns a re-indexed mesh whose UV1 is a unique,
  non-overlapping atlas, with a per-vertex `xref` back to the source vertex so
  other attributes (UV0, colour, tangents) can be gathered onto the unwrapped
  mesh. `UnwrapOptions::max_chart_cost` tunes chart splitting.
- `pack`: a shared atlas packer (`pack_scene_atlas`, `SceneAtlasItem`,
  `ScenePlacement`) for baking a whole scene into one set of atlas pages.
- `scene`: scene bake orchestration (`bake_scene_prepared`, `PreparedObject`,
  `SceneBakeOptions`, `SceneBakePasses`, `BakeGeometry`, `TexelGbuffer`,
  `GiBake`) with progress reporting, calling back into viewport-lib for the GPU
  passes.
- `denoise`: edge-aware guided denoise (`denoise`, `clean`, `DenoiseParams`)
  plus chart-edge dilation (`dilate`) so bilinear sampling never reads the
  gutter.
- `stitch`: position-welded Poisson seam stitching across chart boundaries
  (`stitch`, `StitchGeometry`, `StitchParams`).
- `encode`: pack a cleaned atlas into a neutral `viewport_lib_io::LightmapData`,
  non-directional or dominant-direction (`encode`, `Encoding`).
