//! UV1 unwrap and atlas packing.
//!
//! The surface is welded and its adjacency built ([`mesh`]), cut into charts
//! ([`segment`]), each chart flattened ([`param`]), and the charts packed onto
//! atlas pages ([`atlas`]). The output re-indexes the mesh with vertices split
//! wherever a vertex sits on more than one chart.

mod atlas;
mod mesh;
mod param;
mod segment;

use std::collections::HashMap;

/// Mesh geometry to unwrap. `positions` is one `[x, y, z]` per vertex; `indices`
/// lists triangle corners into it. `normals`, if given, must be one per vertex
/// and is used as a chart-seam hint (charts prefer to break where the normals
/// split) and carried through to the output; when absent, output normals are
/// computed from the geometry.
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
    /// Largest atlas page in texels. With `texels_per_unit` set, charts that do
    /// not fit one page spill onto more; with it 0, the density is chosen so
    /// everything fits one page of this size. If 0, a page grows to fit at the
    /// given density (or, if that is also 0, the target is 1024x1024).
    pub resolution: u32,
    /// World units to texels. If 0, the highest density that fits one
    /// `resolution` page. A 1x1 world quad at `texels_per_unit == 32` covers
    /// about 32x32 texels.
    pub texels_per_unit: f32,
    /// Texels of empty gutter left around each chart, so two charts' texels are
    /// at least twice this apart and dilation has room to work.
    pub padding: u32,
    /// Charts wider or taller than this (in texels) are scaled down. 0 means no
    /// limit.
    pub max_chart_size: u32,
    /// Keep clear every texel bilinear filtering of a chart reads, not only the
    /// texels the chart covers, so filtering at a chart edge never picks up a
    /// neighbouring chart.
    pub bilinear: bool,
    /// How far a chart grows before a new one is cut. Charts grow by taking the
    /// cheapest neighbouring faces, where cost rises with how far a face turns
    /// from the chart's normal and with normal seams crossed, and falls for
    /// faces that close a gap. Higher values give fewer, larger charts (fewer
    /// seams, more distortion to flatten out); lower values give more, flatter
    /// charts. The default is `2.0`.
    pub max_chart_cost: f32,
    /// Vertices closer than this (in object units) count as one point when
    /// working out which faces meet, so a mesh split at hard edges or UV seams
    /// still charts as one surface. 0 uses a millionth of the mesh's
    /// bounding-box diagonal, which joins only points that are the same up to
    /// rounding.
    pub weld_tolerance: f32,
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
            weld_tolerance: 0.0,
        }
    }
}

/// A unique UV1 unwrap packed into a `width` x `height` atlas.
///
/// Vertices are split along chart seams, so the output vertex arrays are a
/// superset of the input: they carry more vertices, re-indexed by [`indices`].
/// Output triangle `i` is input triangle `i`.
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
    /// Atlas width in texels: the extent the charts use, never more than a
    /// requested `resolution`.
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
    /// Atlas page each output vertex was placed on. Triangles with no area are
    /// placed too, collapsed to a point. `u32::MAX` marks the vertices of
    /// triangles left out by [`unwrap_ignoring`], whose [`uv1`](Self::uv1) is
    /// a single point with no texels.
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
    /// The `ignored` mask given to [`unwrap_ignoring`] does not have one entry
    /// per triangle.
    IgnoredCountMismatch,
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
            UnwrapError::IgnoredCountMismatch => {
                write!(f, "the ignored mask does not have one entry per triangle")
            }
        }
    }
}

impl std::error::Error for UnwrapError {}

/// [`unwrap`] several meshes at once, one per thread (up to
/// [`threads`](crate::threads)). Results come back in input order. Each mesh is
/// an independent unwrap, so this is the way to cut setup time for a scene: the
/// whole call takes about as long as its slowest mesh.
pub fn unwrap_many(
    jobs: &[(UnwrapInput<'_>, UnwrapOptions)],
) -> Vec<Result<UnwrapResult, UnwrapError>> {
    // Each unwrap splits its own work too; share the threads out so the two
    // levels do not multiply.
    let budget = (crate::threads() / jobs.len().max(1)).max(1);
    crate::par::map(jobs, |_, (input, opts)| {
        crate::par::with_budget(budget, || unwrap(input, opts))
    })
}

/// Unwrap `input` into a unique, atlas-packed UV1 set.
///
/// Cuts the mesh into charts, flattens and packs them (no input UVs are
/// needed; any given `normals` only hint chart seams) and returns a re-indexed
/// mesh whose [`UnwrapResult::uv1`] gives every triangle its own
/// non-overlapping spot in a `width` x `height` atlas. Output triangle `i` is
/// input triangle `i`.
pub fn unwrap(input: &UnwrapInput, opts: &UnwrapOptions) -> Result<UnwrapResult, UnwrapError> {
    validate(input)?;
    Ok(unwrap_valid(input, opts, None))
}

/// [`unwrap`], leaving out the triangles whose entry in `ignored` (one per
/// triangle) is `true`: geometry that is never lightmapped, such as glass,
/// decals or moving parts. Left-out triangles keep their place in the output
/// but take no atlas space: their vertices get page `u32::MAX` and a UV that
/// covers no texels, and charts do not grow across them.
pub fn unwrap_ignoring(
    input: &UnwrapInput,
    opts: &UnwrapOptions,
    ignored: &[bool],
) -> Result<UnwrapResult, UnwrapError> {
    validate(input)?;
    if ignored.len() != input.indices.len() / 3 {
        return Err(UnwrapError::IgnoredCountMismatch);
    }
    Ok(unwrap_valid(input, opts, Some(ignored)))
}

fn validate(input: &UnwrapInput) -> Result<(), UnwrapError> {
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
    Ok(())
}

fn unwrap_valid(
    input: &UnwrapInput,
    opts: &UnwrapOptions,
    ignored: Option<&[bool]>,
) -> UnwrapResult {
    let positions = input.positions;
    let indices = input.indices;
    let tolerance = if opts.weld_tolerance > 0.0 {
        opts.weld_tolerance
    } else {
        mesh::default_tolerance(positions)
    };
    let topo = mesh::topology(positions, input.normals, indices, tolerance, ignored);
    let groups = segment::charts(
        positions,
        indices,
        &topo,
        opts.max_chart_cost,
        input.normals.is_some(),
    );
    // Charts flatten independently: spread them over threads in blocks, each
    // with its own scratch, and gather them back in order.
    let mut groups = groups;
    let block = groups.len().div_ceil(crate::threads() * 4).max(1);
    let flattened = crate::par::map_blocks(&mut groups, block, |_, block| {
        let mut sets = mesh::FaceSets::new(indices.len() / 3);
        let mut stats = param::Stats::default();
        let mut out = Vec::with_capacity(block.len());
        for faces in block.iter_mut() {
            param::flatten(
                std::mem::take(faces),
                positions,
                indices,
                &topo,
                &mut sets,
                &mut out,
                &mut stats,
            );
        }
        out
    });
    let charts: Vec<param::Chart> = flattened.into_iter().flatten().collect();
    let area: f32 = charts
        .iter()
        .flat_map(|c| &c.faces)
        .map(|&f| topo.face_area[f as usize])
        .sum();
    let atlas = atlas::pack(&charts, area, opts);
    let (inv_w, inv_h) = (1.0 / atlas.width as f32, 1.0 / atlas.height as f32);

    // Chart and slot within it per face; degenerate faces get a chart id past
    // the real ones and collapse to a point.
    const DEGENERATE: u32 = u32::MAX;
    let mut face_slot = vec![(DEGENERATE, 0u32); indices.len() / 3];
    for (ci, c) in charts.iter().enumerate() {
        for (k, &f) in c.faces.iter().enumerate() {
            face_slot[f as usize] = (ci as u32, k as u32);
        }
    }

    let mut out_of: HashMap<(u32, u32), u32> = HashMap::with_capacity(positions.len() * 2);
    let mut out_positions = Vec::with_capacity(positions.len());
    let mut uv1 = Vec::with_capacity(positions.len());
    let mut atlas_index = Vec::with_capacity(positions.len());
    let mut xref = Vec::with_capacity(positions.len());
    let mut out_indices = Vec::with_capacity(indices.len());
    for (f, &(ci, k)) in face_slot.iter().enumerate() {
        for corner in 0..3 {
            let v = indices[f * 3 + corner];
            let owner = if ci == DEGENERATE {
                charts.len() as u32 + f as u32
            } else {
                ci
            };
            let id = *out_of.entry((v, owner)).or_insert_with(|| {
                let (page, uv) = if ci == DEGENERATE {
                    let left_out = ignored.is_some_and(|i| i[f]);
                    (if left_out { u32::MAX } else { 0 }, [0.0, 0.0])
                } else {
                    let c = &charts[ci as usize];
                    let local = c.corners[k as usize * 3 + corner] as usize;
                    let p = atlas.placed[ci as usize];
                    let t = p.texel(c.uv[local], c.extent);
                    (p.page, [t[0] * inv_w, t[1] * inv_h])
                };
                out_positions.push(positions[v as usize]);
                uv1.push(uv);
                atlas_index.push(page);
                xref.push(v);
                xref.len() as u32 - 1
            });
            out_indices.push(id);
        }
    }

    let normals = match input.normals {
        Some(n) => xref.iter().map(|&v| n[v as usize]).collect(),
        None => compute_normals(&out_positions, &out_indices),
    };
    UnwrapResult {
        width: atlas.width,
        height: atlas.height,
        atlas_count: atlas.pages,
        chart_count: charts.len() as u32,
        positions: out_positions,
        normals,
        uv1,
        atlas_index,
        xref,
        indices: out_indices,
    }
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
