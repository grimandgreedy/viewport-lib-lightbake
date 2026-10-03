//! UV1 unwrap and atlas packing via xatlas.

use xatlas_rs_v2::{ChartOptions, IndexData, MeshData, MeshDecl, PackOptions, Xatlas};

/// Mesh geometry to unwrap. `positions` is one `[x, y, z]` per vertex; `indices`
/// lists triangle corners into it. `normals`, if given, must be one per vertex
/// and is passed to xatlas as a chart-seam hint and carried through to the
/// output; when absent, output normals are computed from the geometry.
#[derive(Clone, Copy, Debug)]
pub struct UnwrapInput<'a> {
    /// Object-space vertex positions.
    pub positions: &'a [[f32; 3]],
    /// Optional per-vertex normals, index-parallel with `positions`.
    pub normals: Option<&'a [[f32; 3]]>,
    /// Triangle indices into `positions` (and `normals`).
    pub indices: &'a [u32],
}

/// Atlas sizing and chart-packing controls. [`UnwrapOptions::default`] targets a
/// single roughly 1024x1024 atlas with a one-texel gutter around each chart.
#[derive(Clone, Copy, Debug)]
pub struct UnwrapOptions {
    /// Fixed atlas resolution in texels. If 0, xatlas estimates a resolution
    /// from `texels_per_unit` (or, if that is also 0, a ~1024x1024 atlas).
    pub resolution: u32,
    /// World units to texels. If 0, estimated to approximately match
    /// `resolution`. A 1x1 world quad at `texels_per_unit == 32` covers about
    /// 32x32 texels.
    pub texels_per_unit: f32,
    /// Texels of empty gutter left around each chart, so a texel a chart owns is
    /// never adjacent to another chart's texels under bilinear sampling.
    pub padding: u32,
    /// Charts wider or taller than this (in texels) are scaled down. 0 means no
    /// limit.
    pub max_chart_size: u32,
    /// Leave a half-texel border so bilinear filtering at a chart edge stays
    /// inside the chart.
    pub bilinear: bool,
    /// How far xatlas grows a chart before cutting a new one. Higher values give
    /// fewer, larger charts (so fewer seams, but more distortion); lower values
    /// give more, flatter charts. xatlas' default is `2.0`.
    pub max_chart_cost: f32,
}

impl Default for UnwrapOptions {
    fn default() -> Self {
        UnwrapOptions {
            resolution: 0,
            texels_per_unit: 0.0,
            padding: 1,
            max_chart_size: 0,
            bilinear: true,
            max_chart_cost: 2.0,
        }
    }
}

/// A unique UV1 unwrap packed into a `width` x `height` atlas.
///
/// xatlas splits vertices along chart seams, so the output vertex arrays are a
/// superset of the input: they carry more vertices, re-indexed by [`indices`].
/// [`positions`], [`normals`], [`uv1`], [`atlas_index`], and [`xref`] are all
/// index-parallel, one entry per output vertex. [`uv1`] is normalised to
/// `[0, 1]`. Feed [`positions`], [`normals`], [`uv1`], and [`indices`] straight
/// into a texel G-buffer pass.
///
/// [`indices`]: Self::indices
/// [`positions`]: Self::positions
/// [`normals`]: Self::normals
/// [`uv1`]: Self::uv1
/// [`atlas_index`]: Self::atlas_index
/// [`xref`]: Self::xref
pub struct UnwrapResult {
    /// Atlas width in texels (the actual size xatlas packed into, which may be
    /// smaller than a requested `resolution`).
    pub width: u32,
    /// Atlas height in texels.
    pub height: u32,
    /// Number of atlas pages. Charts that do not fit one page spill onto
    /// further pages; [`atlas_index`] says which page each vertex lands on. A
    /// single-page lightmap wants this to be 1: raise `resolution` or lower
    /// `texels_per_unit` if it is not.
    ///
    /// [`atlas_index`]: Self::atlas_index
    pub atlas_count: u32,
    /// Number of charts the surface was cut into.
    pub chart_count: u32,
    /// Object-space position per output vertex, gathered from the input by
    /// [`xref`](Self::xref).
    pub positions: Vec<[f32; 3]>,
    /// Normal per output vertex: the input normal gathered by
    /// [`xref`](Self::xref) when the input had normals, otherwise an
    /// area-weighted normal computed from the output geometry.
    pub normals: Vec<[f32; 3]>,
    /// Lightmap UV per output vertex, normalised to `[0, 1]` by the atlas size.
    pub uv1: Vec<[f32; 2]>,
    /// Atlas page each output vertex was placed on. `u32::MAX` marks a vertex
    /// xatlas could not place (its [`uv1`](Self::uv1) is meaningless).
    pub atlas_index: Vec<u32>,
    /// Input vertex each output vertex came from. Use it to carry any other
    /// per-vertex attribute (art UV0, colour, tangents) onto the unwrapped mesh.
    pub xref: Vec<u32>,
    /// Triangle indices into the output vertex arrays.
    pub indices: Vec<u32>,
}

/// Why an [`unwrap`] call failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnwrapError {
    /// No positions, or no indices, were given.
    EmptyMesh,
    /// `indices.len()` is not a multiple of 3.
    IndicesNotTriangles,
    /// `normals` was given but is shorter than `positions`.
    NormalCountMismatch,
    /// An index points past the end of `positions`.
    IndexOutOfRange,
    /// xatlas rejected the mesh.
    Xatlas(String),
}

impl std::fmt::Display for UnwrapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UnwrapError::EmptyMesh => write!(f, "mesh has no positions or no indices"),
            UnwrapError::IndicesNotTriangles => {
                write!(f, "index count is not a multiple of 3")
            }
            UnwrapError::NormalCountMismatch => {
                write!(f, "fewer normals than positions")
            }
            UnwrapError::IndexOutOfRange => write!(f, "an index is past the end of positions"),
            UnwrapError::Xatlas(msg) => write!(f, "xatlas: {msg}"),
        }
    }
}

impl std::error::Error for UnwrapError {}

/// Unwrap `input` into a unique, atlas-packed UV1 set.
///
/// Runs xatlas' chart-compute and pack over the mesh (no input UVs are needed;
/// any given `normals` only hint chart seams) and returns a re-indexed mesh
/// whose [`UnwrapResult::uv1`] gives every triangle its own non-overlapping spot
/// in a `width` x `height` atlas.
/// [`unwrap`] several meshes at once, one per thread (up to
/// [`threads`](crate::threads)). Results come back in input order. Each mesh is
/// an independent xatlas run, so this is the way to cut setup time for a scene:
/// the whole call takes about as long as its slowest mesh.
pub fn unwrap_many(
    jobs: &[(UnwrapInput<'_>, UnwrapOptions)],
) -> Vec<Result<UnwrapResult, UnwrapError>> {
    crate::par::map(jobs, |_, (input, opts)| unwrap(input, opts))
}

pub fn unwrap(input: &UnwrapInput, opts: &UnwrapOptions) -> Result<UnwrapResult, UnwrapError> {
    if input.positions.is_empty() || input.indices.is_empty() {
        return Err(UnwrapError::EmptyMesh);
    }
    if input.indices.len() % 3 != 0 {
        return Err(UnwrapError::IndicesNotTriangles);
    }
    if let Some(n) = input.normals {
        if n.len() < input.positions.len() {
            return Err(UnwrapError::NormalCountMismatch);
        }
    }
    let vertex_count = input.positions.len();
    if input.indices.iter().any(|&i| i as usize >= vertex_count) {
        return Err(UnwrapError::IndexOutOfRange);
    }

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

/// Area-weighted vertex normals for a mesh with no authored normals. Each face's
/// geometric normal is added to its three corners (the un-normalised cross
/// product already weights by twice the triangle area), then each vertex is
/// normalised. Degenerate vertices fall back to `+Z`.
fn compute_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0f32; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (
            positions[tri[0] as usize],
            positions[tri[1] as usize],
            positions[tri[2] as usize],
        );
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        for &i in tri {
            let v = &mut acc[i as usize];
            v[0] += n[0];
            v[1] += n[1];
            v[2] += n[2];
        }
    }
    for v in &mut acc {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if len > 1e-12 {
            v[0] /= len;
            v[1] /= len;
            v[2] /= len;
        } else {
            *v = [0.0, 0.0, 1.0];
        }
    }
    acc
}

/// Reinterpret a slice of `[f32; N]` as bytes without an external dependency.
/// `T` here is always `[f32; 3]`, which is `#[repr(Rust)]` but has no padding and
/// is `Copy`, so a flat byte view is sound and matches xatlas' stride reads.
fn bytemuck_cast<const N: usize>(data: &[[f32; N]]) -> &[u8] {
    // SAFETY: `[f32; N]` is a contiguous block of `N * 4` bytes with no padding;
    // the resulting slice covers exactly `data`'s bytes and shares its lifetime.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}
