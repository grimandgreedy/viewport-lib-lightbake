# `viewport-lib-lightbake`

Offline lightmap bake tools for `viewport-lib`: UV1 unwrapping, denoise, and encode.

A lightmap stores lighting per surface point, so every point needs its own spot
in a texture. Art UVs (UV0) tile and overlap, so a lightmap needs a second,
unique UV set (UV1). This crate produces UV1 and the CPU-side steps around a bake.

## Unwrap

`unwrap` takes a triangle mesh and returns a re-indexed mesh whose UV1 is a
unique, non-overlapping atlas. It cuts the surface into charts, flattens each
one (a plane projection where that is close enough, a least-squares conformal
map where it is not), and packs the charts onto atlas pages as bit images.

```rust
use viewport_lib_lightbake::{unwrap, UnwrapInput, UnwrapOptions};

let atlas = unwrap(
    &UnwrapInput {
        positions: &positions, // &[[f32; 3]]
        normals: None,         // Option<&[[f32; 3]]>, a chart-seam hint
        indices: &indices,     // &[u32]
    },
    &UnwrapOptions::default(),
)?;
// atlas.width x atlas.height is the atlas size.
// atlas.positions / normals / uv1 / indices are the re-indexed mesh (uv1 in [0, 1]).
```

Vertices are split along chart seams, so the output is a superset of the input,
and output triangle `i` is input triangle `i`. Each output vertex carries
`xref`, the input vertex it came from, so any other attribute (UV0, colour,
tangents) can be gathered onto the unwrapped mesh.

`unwrap_ignoring` takes a per-triangle mask of geometry to leave out of the
lightmap; those triangles stay in the output but get no atlas space.

The chart growth follows the approach of [xatlas](https://github.com/jpcy/xatlas).

## The bake pipeline

1. **Unwrap** (`unwrap`): UV1 charts packed into an atlas.
2. **Texel G-buffer** (`viewport-lib`, `bake` feature): rasterise the unwrapped
   mesh into atlas space for a world position and normal per texel.
3. **GI solve** (`viewport-lib`, `raytrace` feature): shoot the GI hemisphere
   from each texel and store incident radiance.
4. **Denoise** (`denoise`): edge-aware denoise plus chart-edge dilation so
   bilinear sampling never reads the gutter.
5. **Encode** (`encode`): pack the result into a neutral
   `viewport_lib_io::LightmapData`.

Steps 1, 4, and 5 are CPU-only and live here. Steps 2 and 3 are GPU steps in
`viewport-lib`, a dev-dependency used only by the example; the library itself
depends only on `viewport-lib-io`.

`examples/lightmap_bake.rs` runs the whole pipeline end to end and writes
before/after PPMs so the denoise is visible:

```
cargo run --release --example lightmap_bake
```

## Versions

| viewport-lib-lightbake | viewport-lib-io |
| --- | --- |
| 0.3.0 | 0.10 |
| 0.2.0 | 0.9 |
| 0.1.0 | 0.3 |

## Building

Pure Rust: no C++ compiler, submodules or system libraries are needed, and the
library builds for `wasm32-unknown-unknown`.
