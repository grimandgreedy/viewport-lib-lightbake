//! The unwrap through xatlas, kept as a reference to compare the native unwrap
//! against.

use super::{UnwrapError, UnwrapInput, UnwrapOptions, UnwrapResult, compute_normals};
use xatlas_rs_v2::{ChartOptions, IndexData, MeshData, MeshDecl, PackOptions, Xatlas};

/// [`super::unwrap`] through xatlas. `input` must already be validated.
pub(super) fn unwrap(
    input: &UnwrapInput,
    opts: &UnwrapOptions,
) -> Result<UnwrapResult, UnwrapError> {
    // xatlas reads position/normal/uv data as raw byte slices with a stride.
    let pos_bytes: &[u8] = bytemuck_cast(input.positions);
    let nrm_bytes: Option<&[u8]> = input.normals.map(bytemuck_cast);

    // The decl borrows the byte slices for as long as the atlas lives, so it is
    // declared before the atlas (dropped after it).
    let decl = MeshDecl {
        vertex_position_data: MeshData::WithStride {
            data: pos_bytes,
            stride: 12,
        },
        vertex_normal_data: nrm_bytes.map(|d| MeshData::WithStride {
            data: d,
            stride: 12,
        }),
        index_data: Some(IndexData::U32(input.indices)),
        ..Default::default()
    };

    let mut atlas = Xatlas::new();
    atlas
        .add_mesh(&decl)
        .map_err(|e| UnwrapError::Xatlas(format!("{e:?}")))?;

    let chart_opts = ChartOptions {
        // A given normal set is a facing hint, not a UV set: respect normal
        // seams, do not treat the input as authored UVs.
        use_input_mesh_uvs: false,
        fix_winding: true,
        max_cost: opts.max_chart_cost,
        ..Default::default()
    };
    let pack_opts = PackOptions {
        resolution: opts.resolution,
        texels_per_unit: opts.texels_per_unit,
        padding: opts.padding,
        max_chart_size: opts.max_chart_size,
        bilinear: opts.bilinear,
        ..Default::default()
    };
    atlas.generate(&chart_opts, &pack_opts);

    let width = atlas.width();
    let height = atlas.height();
    if width == 0 || height == 0 {
        return Err(UnwrapError::Xatlas("packed to an empty atlas".into()));
    }
    let inv_w = 1.0 / width as f32;
    let inv_h = 1.0 / height as f32;

    let meshes = atlas.meshes();
    let mesh = meshes
        .first()
        .ok_or_else(|| UnwrapError::Xatlas("no output mesh".into()))?;

    let out_count = mesh.vertex_array.len();
    let mut positions = Vec::with_capacity(out_count);
    let mut uv1 = Vec::with_capacity(out_count);
    let mut atlas_index = Vec::with_capacity(out_count);
    let mut xref = Vec::with_capacity(out_count);
    for v in &mesh.vertex_array {
        let src = v.xref as usize;
        positions.push(input.positions[src]);
        // xatlas hands back UVs in atlas-texel space; normalise to [0, 1].
        uv1.push([v.uv[0] * inv_w, v.uv[1] * inv_h]);
        atlas_index.push(if v.atlas_index < 0 {
            u32::MAX
        } else {
            v.atlas_index as u32
        });
        xref.push(v.xref);
    }

    let indices: Vec<u32> = mesh.index_array.to_vec();

    let normals = match input.normals {
        Some(n) => mesh
            .vertex_array
            .iter()
            .map(|v| n[v.xref as usize])
            .collect(),
        None => compute_normals(&positions, &indices),
    };

    Ok(UnwrapResult {
        width,
        height,
        atlas_count: atlas.atlas_count(),
        chart_count: atlas.chart_count(),
        positions,
        normals,
        uv1,
        atlas_index,
        xref,
        indices,
    })
}

/// Reinterpret a slice of `[f32; N]` as bytes without an external dependency.
/// `T` here is always `[f32; 3]`, which is `#[repr(Rust)]` but has no padding and
/// is `Copy`, so a flat byte view is sound and matches xatlas' stride reads.
fn bytemuck_cast<const N: usize>(data: &[[f32; N]]) -> &[u8] {
    // SAFETY: `[f32; N]` is a contiguous block of `N * 4` bytes with no padding;
    // the resulting slice covers exactly `data`'s bytes and shares its lifetime.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}
