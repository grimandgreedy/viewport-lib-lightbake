# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-11-15

### Changed
- Requires `viewport-lib-io` 0.10, for viewport-lib 0.24.

## [0.2.0] - 2026-11-03

### Added
- `unwrap_ignoring`: `unwrap` with a per-triangle mask of geometry to leave out
  of the lightmap (glass, decals, moving parts). Left-out triangles keep their
  place in the output with page `u32::MAX` and no atlas space, and charts do not
  grow across them. A mask of the wrong length is
  `UnwrapError::IgnoredCountMismatch`.
- `UnwrapOptions::weld_tolerance`: how close two vertices must be to count as
  one point when charting, so a mesh split by a hairline crack still charts as
  one surface. `0`, the default, joins only points equal up to rounding.
- `scene`: `SceneBakeJob`, a prepared scene bake advanced a step at a time so an
  application keeps drawing while it bakes. Its GPU passes come through the new
  `SceneBakeJobPasses` trait, which starts each pass and then polls it;
  `step(&mut passes)` moves the bake on as far as it goes without waiting and
  returns the packed atlas once. Each object's CPU cleanup runs on a thread of
  its own while the next object's GPU passes run. The result is the one
  `bake_scene_prepared` gives, which is now built on the job; its `Baked`
  reports still arrive in object order.
- `SceneBakeJob::placements`, `page_size` and `layers`: the atlas layout is
  fixed when the job is created, so objects can be bound before the bake
  finishes.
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
  high-sample reference for a range of sample counts, denoise pass counts and
  colour sigmas, and `--dump DIR` writes the atlases for a look by eye.

### Changed
- Depends on `viewport-lib-io` 0.9, which pairs with viewport-lib 0.23, and
  needs Rust 1.96.1 as io 0.9 does.
- `unwrap` is pure Rust and no longer needs a C++ compiler; the crate builds
  for wasm. Charts are grown from seeds by normal deviation and seam cost,
  flattened by plane projection or a least-squares conformal map, and packed
  as bit images. Atlases differ from before, so existing bakes need re-baking.
  On the viewport-lib showcase the unwrap is about 5x faster, curved meshes
  get fewer charts and shorter seams, and texel density is more even. An atlas
  now never exceeds `UnwrapOptions::resolution`; before, a `resolution` with no
  `texels_per_unit` could come back larger. Output triangle `i` is input
  triangle `i`.
- `UnwrapError::Xatlas` is gone: an unwrap of a valid mesh no longer fails.
- `UnwrapOptions::max_chart_cost` keeps its default of `2.0` and its meaning
  (higher, fewer and larger charts), but its scale is the new unwrap's own.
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

- `SceneBakeJob` cleans objects on a fixed set of worker threads instead of a
  thread per object, shares the cores among the cleanups running at once, and
  stops starting GPU passes while a couple of cleanups per worker are queued.
  At 3000 small objects this cuts the threads in flight from about 150 to 28,
  system time by about 6x and peak memory by about 0.8 GB. Results are
  unchanged.

- `denoise` also stops at changes in brightness (new
  `DenoiseParams::colour_sigma`, default `0.25`), compared through a 3x3
  average so lone noisy texels are still smoothed. Without it the wider passes
  smeared shadow edges and contact shading: against a 1024-sample reference the
  default denoise at 64 samples was 6.7% off (worse than not denoising), and is
  now 2.3% off; at 16 samples it is 2.5% off, so bakes can use about a quarter
  of the samples. This changes every denoised lightmap. Set `colour_sigma` to
  `0.0` for the old filter. Denoise takes about 50% longer.

- `SceneBakeJob` copies each object into the shared atlas as its cleanup
  finishes and drops the object's own atlas, instead of holding every object
  until the end and packing then. At 3000 small objects (about 100 Mtexel) this
  cuts peak memory by about a third, with the same output and time.

### Fixed
- `stitch` no longer stitches across hard edges. It pulled the two sides of
  every seam together, including box edges, cylinder rims and flat-shaded
  facets, where the lighting really differs, and spread the error into the
  faces: against traced ground truth a split-normal cube baked 13% off (p99 32
  display codes) and now bakes 0.4% off (p99 1.1), the reference's own noise.
  A seam is left alone where its two faces meet at more than the new
  `StitchParams::crease_angle` (default about 35 degrees), or where the shading
  normals in the new `StitchGeometry::normals` field (the unwrap's normals)
  differ across it. Struct literals of `StitchGeometry` need the new field; the
  scene bake passes its normals.
- `stitch` no longer treats a triangle whose corners share one UV point as a
  side of a seam. Such a triangle tied the chart edge next to it to the texel
  under that point.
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
