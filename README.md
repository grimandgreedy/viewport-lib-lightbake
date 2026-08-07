# `viewport-lib-bake`

Offline lightmap bake tools for applications built on `viewport-lib`.

A lightmap stores precomputed lighting per surface point, so every point needs a
unique spot in a texture. Art UVs (UV0) tile and overlap and cannot do that; a
lightmap needs a second, unique UV set (UV1). This crate produces UV1.

## What it does

`unwrap` takes a triangle mesh and returns a re-indexed mesh whose UV1 is a
unique, non-overlapping unwrap packed into an atlas. It wraps
[xatlas](https://github.com/jpcy/xatlas) (via `xatlas-rs-v2`): xatlas cuts the
surface into charts, parameterises each, and packs them into one or more atlas
pages.

```rust
use viewport_lib_bake::{unwrap, UnwrapInput, UnwrapOptions};

let input = UnwrapInput {
    positions: &positions,   // &[[f32; 3]]
    normals: None,           // Option<&[[f32; 3]]>, a chart-seam hint if given
    indices: &indices,       // &[u32], triangle corners
};
let atlas = unwrap(&input, &UnwrapOptions::default())?;
// atlas.width x atlas.height is the atlas size.
// atlas.positions / atlas.normals / atlas.uv1 / atlas.indices are the
// re-indexed mesh; atlas.uv1 is normalised to [0, 1].
```

xatlas splits vertices along chart seams, so the output vertex arrays are a
superset of the input. Each output vertex carries `xref`, the index of the input
vertex it came from, so any other per-vertex attribute (art UV0, colour,
tangents) can be gathered onto the unwrapped mesh.

## The pipeline

An offline lightmap bake runs as:

1. **Unwrap** (`unwrap`, this crate): UV1 charts packed into an atlas.
2. **Texel G-buffer** (`viewport-lib`, `bake` feature): rasterise the unwrapped
   mesh into atlas space to record a world position and normal per texel.
3. **GI solve** (`viewport-lib`, `raytrace` feature, `bake_lightmap` /
   `bake_lightmap_directional`): shoot the GI hemisphere from each texel and
   store incident radiance, optionally with a dominant light direction.
4. **Denoise** (`denoise`, this crate): a guided edge-aware denoise of the noisy
   atlas, plus chart-edge dilation so bilinear sampling never reads the gutter.
5. **Encode** (`encode`, this crate): pack the cleaned atlas into a neutral
   `viewport_lib_io::LightmapData` (non-directional, or dominant-direction).

Steps 1, 4, and 5 are CPU-only and live here; the GPU steps (2, 3) live in
`viewport-lib`. The library depends only on xatlas and `viewport-lib-io` (for the
neutral lightmap type); `viewport-lib` is a dev-dependency used by the example.

## End-to-end example

`examples/lightmap_bake.rs` runs the whole pipeline as a proof: it unwraps a
floor mesh, path-traces a directional GI bake with a floating occluder cube,
denoises it, and encodes it. It writes `lightmap_raw.ppm` and
`lightmap_clean.ppm` so the denoise is visible, with the cube's shadow projected
into UV space.

```
cargo run --release --example lightmap_bake
```

## Building

Building pulls xatlas' vendored C++ source, so a C++ compiler is required (the
`xatlas-rs-v2` build uses `cc` and `bindgen`). No git submodules or system
libraries are needed.

## License

GPL-3.0-only.
