//! One-call scene lightmap bake.
//!
//! [`bake_scene`] runs the whole offline pipeline for a set of objects and hands
//! back a single shared lightmap atlas plus per-object placement: unwrap every
//! object, shoot its GI, denoise / stitch / dilate / encode it, then pack all of
//! them into one texture array. The result is everything a renderer needs to
//! upload one atlas and bind each object with `set_scene_lightmap`.
//!
//! The two GPU steps (rasterising a texel G-buffer and solving GI) live in the
//! renderer crate, not here, so this crate stays CPU-only. The caller passes them
//! in through [`SceneBakePasses`]; the implementor owns the device, queue, and
//! the whole-scene occluder/light setup that the GI solve integrates against.

use crate::denoise::{DenoiseParams, denoise, dilate};
use crate::encode::encode_non_directional;
use crate::stitch::{StitchGeometry, StitchParams, stitch};
use crate::{
    SceneAtlasItem, ScenePlacement, UnwrapInput, UnwrapOptions, UnwrapResult, pack_scene_atlas,
    unwrap,
};

/// One object to bake. Local geometry plus a world transform; UV1 is produced by
/// the unwrap inside [`bake_scene`], so the caller does not supply it.
pub struct SceneBakeObject<'a> {
    /// Local-space vertex positions.
    pub positions: &'a [[f32; 3]],
    /// Local-space vertex normals, index-parallel to `positions`.
    pub normals: &'a [[f32; 3]],
    /// Triangle indices into `positions`.
    pub indices: &'a [u32],
    /// World transform (column-major 4x4, as `glam::Mat4::to_cols_array_2d`).
    pub model: [[f32; 4]; 4],
}

/// The unwrapped geometry for one object, handed to the GPU passes. The unwrap
/// re-indexes the mesh (splitting vertices along chart seams), so this is what the
/// caller must also upload and render for UV1 to line up.
pub struct BakeGeometry<'a> {
    /// Unwrapped local-space positions.
    pub positions: &'a [[f32; 3]],
    /// Unwrapped local-space normals.
    pub normals: &'a [[f32; 3]],
    /// Unique lightmap UV1 in `[0, 1]`, one per unwrapped vertex.
    pub uv1: &'a [[f32; 2]],
    /// Triangle indices into the unwrapped vertices.
    pub indices: &'a [u32],
    /// The object's world transform.
    pub model: [[f32; 4]; 4],
}

/// Per-texel world position and normal for one object's atlas. Produced by the
/// renderer's texel G-buffer pass. Uncovered texels should carry a zero (or
/// otherwise clearly out-of-surface) position; the GI solve leaves them dark.
pub struct TexelGbuffer {
    /// Atlas width in texels.
    pub width: u32,
    /// Atlas height in texels.
    pub height: u32,
    /// World position behind each texel, row-major (`xyz` + a coverage-ish `w`).
    pub world_pos: Vec<[f32; 4]>,
    /// World normal behind each texel, row-major.
    pub world_normal: Vec<[f32; 4]>,
}

/// The GI solve's output for one object's atlas: incident radiance per texel, with
/// coverage in `w` (`> 0.5` = a covered texel).
pub struct GiBake {
    /// Incident radiance atlas, row-major RGBA flattened (`width * height * 4`).
    pub irradiance: Vec<f32>,
}

/// The two GPU passes [`bake_scene`] calls per object. The implementor owns the
/// device and queue and the whole-scene occluder/light setup that `solve_gi`
/// integrates against, so `solve_gi` sees every object as an occluder, not just
/// the one being baked.
pub trait SceneBakePasses {
    /// Rasterise one object's texel G-buffer at `width` x `height` atlas space.
    fn texel_gbuffer(&mut self, geom: &BakeGeometry<'_>, width: u32, height: u32) -> TexelGbuffer;
    /// Solve GI for one object's texels against the whole scene.
    fn solve_gi(&mut self, gbuffer: &TexelGbuffer) -> GiBake;
}

/// Knobs for [`bake_scene`].
pub struct SceneBakeOptions {
    /// Requested per-object unwrap atlas resolution (see [`UnwrapOptions::resolution`]).
    pub unwrap_resolution: u32,
    /// Per-object unwrap density (see [`UnwrapOptions::texels_per_unit`]). 0 lets
    /// xatlas estimate a density that fits one page.
    pub texels_per_unit: f32,
    /// Run the guided denoiser. Off keeps the raw Monte-Carlo bake.
    pub denoise: bool,
    /// Size of each shared atlas page. Make it at least as large as the biggest
    /// object's unwrap, or that object is clamped.
    pub page_size: u32,
    /// Gutter between packed objects, so one object's dilated charts never bleed
    /// into a neighbour's under bilinear sampling.
    pub padding: u32,
}

impl Default for SceneBakeOptions {
    fn default() -> Self {
        SceneBakeOptions {
            unwrap_resolution: 512,
            texels_per_unit: 0.0,
            denoise: true,
            page_size: 2048,
            padding: 8,
        }
    }
}

/// A stage of a scene bake, reported to a progress callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakeStage {
    /// One object finished unwrapping. Only [`bake_scene_with_progress`] emits this
    /// (the prepared path has no unwrap step).
    Unwrapped,
    /// One object finished its GI bake and CPU cleanup (denoise / stitch / dilate /
    /// encode).
    Baked,
    /// Every object was packed and blitted into the shared atlas. Emitted once, at
    /// the end; its `object` field is the object count.
    Packed,
}

/// A progress update for a scene bake, passed to the callback of
/// [`bake_scene_with_progress`] / [`bake_scene_prepared_with_progress`].
#[derive(Clone, Copy, Debug)]
pub struct BakeProgress {
    /// Index of the object this update is about (equal to `total` for the final
    /// [`BakeStage::Packed`]).
    pub object: usize,
    /// Total number of objects in the bake.
    pub total: usize,
    /// The stage that just completed.
    pub stage: BakeStage,
}

/// What a progress callback returns: keep baking or stop early. A [`Cancel`] makes
/// the bake return `None` without packing a partial atlas.
///
/// [`Cancel`]: BakeControl::Cancel
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakeControl {
    /// Keep baking.
    Continue,
    /// Stop the bake; `bake_scene*_with_progress` returns `None`.
    Cancel,
}

/// One object's baked result: the unwrapped geometry to upload and render, plus
/// its placement in the shared atlas. Feed `uv1` + `layer` + `scale_bias` to
/// `set_scene_lightmap` on the mesh built from `positions` / `normals` / `indices`.
pub struct BakedObject {
    /// Unwrapped local-space positions (upload these, not the input mesh).
    pub positions: Vec<[f32; 3]>,
    /// Unwrapped local-space normals.
    pub normals: Vec<[f32; 3]>,
    /// Triangle indices into the unwrapped vertices.
    pub indices: Vec<u32>,
    /// Unique lightmap UV1, one per unwrapped vertex.
    pub uv1: Vec<[f32; 2]>,
    /// Atlas page (array layer) this object was packed onto.
    pub layer: u32,
    /// Maps `uv1` onto the object's rectangle of the shared atlas:
    /// `lm_uv = uv1 * scale_bias.xy + scale_bias.zw`.
    pub scale_bias: [f32; 4],
}

/// The whole scene's baked lighting: one shared radiance atlas array plus one
/// [`BakedObject`] per input object (in input order).
pub struct SceneBake {
    /// Width and height of each shared atlas page, in texels.
    pub page_size: u32,
    /// Number of atlas pages (array layers).
    pub layers: u32,
    /// Linear HDR radiance (incident irradiance / pi), row-major RGBA, layer-major
    /// across pages: upload as an `Rgba16Float` texture array of `layers` layers.
    pub radiance: Vec<f32>,
    /// One result per input object, in input order.
    pub objects: Vec<BakedObject>,
}

/// A pre-unwrapped object to bake. Unlike [`SceneBakeObject`], the caller supplies
/// UV1 and the atlas size, so [`bake_scene_prepared`] skips the unwrap. Use this
/// when unwrapping is a separate step: an offline tool, an importer, or a renderer
/// that already holds unwrapped meshes.
pub struct PreparedObject<'a> {
    /// Unwrapped local-space positions.
    pub positions: &'a [[f32; 3]],
    /// Unwrapped local-space normals.
    pub normals: &'a [[f32; 3]],
    /// Unique lightmap UV1 in `[0, 1]`, one per vertex.
    pub uv1: &'a [[f32; 2]],
    /// Triangle indices.
    pub indices: &'a [u32],
    /// Atlas width this object's UV1 is normalised to.
    pub width: u32,
    /// Atlas height.
    pub height: u32,
    /// World transform (column-major 4x4).
    pub model: [[f32; 4]; 4],
}

/// The packed result of [`bake_scene_prepared`]: one shared radiance atlas plus a
/// placement per input object (index-parallel). The caller already owns the
/// geometry, so only the atlas placement is returned.
pub struct PreparedSceneBake {
    /// Width and height of each shared atlas page, in texels.
    pub page_size: u32,
    /// Number of atlas pages (array layers).
    pub layers: u32,
    /// Linear HDR radiance (`E / pi`), row-major RGBA, layer-major across pages.
    pub radiance: Vec<f32>,
    /// One placement per input object, in input order.
    pub placements: Vec<crate::ScenePlacement>,
}

/// Bake one prepared object down to its radiance atlas (`E / pi`): rasterise its
/// texel G-buffer, solve GI, then denoise / stitch / dilate / encode. Returns
/// `(width, height, radiance)`. Shared by the full bake and the incremental
/// re-bake so both produce identical per-object output.
fn bake_one_object(
    obj: &PreparedObject<'_>,
    passes: &mut dyn SceneBakePasses,
    opts: &SceneBakeOptions,
) -> (u32, u32, Vec<f32>) {
    let inv_pi = 1.0 / std::f32::consts::PI;
    let (w, h) = (obj.width, obj.height);
    let gbuf = passes.texel_gbuffer(
        &BakeGeometry {
            positions: obj.positions,
            normals: obj.normals,
            uv1: obj.uv1,
            indices: obj.indices,
            model: obj.model,
        },
        w,
        h,
    );
    let gi = passes.solve_gi(&gbuf);

    // CPU cleanup: denoise (optional), stitch chart seams, dilate the gutter,
    // encode.
    let raw: Vec<[f32; 4]> = gi
        .irradiance
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    let denoised = if opts.denoise {
        denoise(
            &raw,
            &gbuf.world_pos,
            &gbuf.world_normal,
            w,
            h,
            &DenoiseParams::default(),
        )
    } else {
        raw
    };
    let stitched = stitch(
        &denoised,
        w,
        h,
        &StitchGeometry {
            positions: obj.positions,
            uv1: obj.uv1,
            indices: obj.indices,
        },
        &StitchParams::default(),
    );
    let cleaned = dilate(&stitched, w, h, 6);
    let lm = encode_non_directional(w, h, &cleaned);

    let mut radiance = vec![0.0f32; (w * h) as usize * 4];
    for (t, px) in lm.radiance().iter().enumerate() {
        if px[3] <= 0.5 {
            continue;
        }
        radiance[t * 4] = px[0] * inv_pi;
        radiance[t * 4 + 1] = px[1] * inv_pi;
        radiance[t * 4 + 2] = px[2] * inv_pi;
        radiance[t * 4 + 3] = 1.0;
    }
    (w, h, radiance)
}

/// Unwrap every object, several at once (up to [`crate::threads`]). Each
/// [`BakeStage::Unwrapped`] report fires on the calling thread as that object
/// finishes, so reports can arrive out of object order. A cancel stops new
/// unwraps from starting, waits for the ones running, and returns `None`.
fn unwrap_with_progress(
    objects: &[SceneBakeObject<'_>],
    opts: &UnwrapOptions,
    progress: &mut dyn FnMut(BakeProgress) -> BakeControl,
) -> Option<Vec<UnwrapResult>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let total = objects.len();
    let run = |obj: &SceneBakeObject<'_>| {
        unwrap(
            &UnwrapInput {
                positions: obj.positions,
                normals: Some(obj.normals),
                indices: obj.indices,
            },
            opts,
        )
        .expect("scene bake unwrap")
    };
    let workers = crate::threads().min(total);
    if workers <= 1 {
        let mut out = Vec::with_capacity(total);
        for (i, obj) in objects.iter().enumerate() {
            out.push(run(obj));
            let report = BakeProgress {
                object: i,
                total,
                stage: BakeStage::Unwrapped,
            };
            if progress(report) == BakeControl::Cancel {
                return None;
            }
        }
        return Some(out);
    }

    let next = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel::<(usize, UnwrapResult)>();
    let mut out: Vec<Option<UnwrapResult>> = (0..total).map(|_| None).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            let tx = tx.clone();
            let (next, cancelled, run) = (&next, &cancelled, &run);
            s.spawn(move || {
                while !cancelled.load(Ordering::Relaxed) {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(obj) = objects.get(i) else { break };
                    if tx.send((i, run(obj))).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        // Report on this thread as each unwrap lands; the loop ends once every
        // worker has finished and dropped its sender.
        for (i, un) in rx {
            out[i] = Some(un);
            if cancelled.load(Ordering::Relaxed) {
                continue;
            }
            let report = BakeProgress {
                object: i,
                total,
                stage: BakeStage::Unwrapped,
            };
            if progress(report) == BakeControl::Cancel {
                cancelled.store(true, Ordering::Relaxed);
            }
        }
    });
    if cancelled.load(Ordering::Relaxed) {
        return None;
    }
    Some(
        out.into_iter()
            .map(|u| u.expect("every object unwrapped"))
            .collect(),
    )
}

/// Blit one object's `(src_w, src_h)` radiance into its rectangle of the shared
/// atlas (`page` x `page` per layer). Clamped to the placement rectangle, so an
/// object slightly larger than its slot is cropped rather than overrunning.
fn blit_object(
    atlas: &mut [f32],
    page: u32,
    pl: &ScenePlacement,
    src_w: u32,
    src_h: u32,
    rad: &[f32],
) {
    let bw = src_w.min(pl.width);
    let bh = src_h.min(pl.height);
    for row in 0..bh {
        for col in 0..bw {
            let s = ((row * src_w + col) * 4) as usize;
            let d = (((pl.layer * page * page) + (pl.y + row) * page + (pl.x + col)) * 4) as usize;
            atlas[d..d + 4].copy_from_slice(&rad[s..s + 4]);
        }
    }
}

/// Re-bake only the objects that changed, reusing a prior bake's atlas layout.
///
/// Given a [`PreparedSceneBake`] from a previous [`bake_scene_prepared`] and the
/// same objects (index-parallel to `prior.placements`), re-solve just the
/// `changed` objects and blit their new radiance into their existing atlas
/// rectangles; every other object keeps its prior pixels. The packing is not
/// re-run, so placements, page size, and layer count are unchanged: `set_scene_lightmap`
/// arguments stay valid and only the atlas contents move.
///
/// This is the incremental path for editing a large scene: when one object moves
/// or its material changes, re-bake it (and any object whose lighting it
/// affects, since `solve_gi` integrates against the whole current scene) instead
/// of the entire level. A changed object should keep its atlas size (`width` /
/// `height`); if it grew, the blit is cropped to its prior rectangle.
pub fn rebake_scene_prepared(
    prior: &PreparedSceneBake,
    objects: &[PreparedObject<'_>],
    changed: &[usize],
    passes: &mut dyn SceneBakePasses,
    opts: &SceneBakeOptions,
) -> PreparedSceneBake {
    rebake_scene_prepared_with_progress(prior, objects, changed, passes, opts, &mut |_| {
        BakeControl::Continue
    })
    .expect("a never-cancelling re-bake cannot be cancelled")
}

/// [`rebake_scene_prepared`] with progress reporting and cancellation.
///
/// `progress` fires [`BakeStage::Baked`] once per re-baked object (its `object`
/// is the object's index in `objects`) and [`BakeStage::Packed`] once at the end;
/// `total` is the whole object count, not the changed count. Returning
/// [`BakeControl::Cancel`] stops and returns `None`, leaving the prior bake
/// untouched (the caller still holds it).
pub fn rebake_scene_prepared_with_progress(
    prior: &PreparedSceneBake,
    objects: &[PreparedObject<'_>],
    changed: &[usize],
    passes: &mut dyn SceneBakePasses,
    opts: &SceneBakeOptions,
    progress: &mut dyn FnMut(BakeProgress) -> BakeControl,
) -> Option<PreparedSceneBake> {
    debug_assert_eq!(
        objects.len(),
        prior.placements.len(),
        "incremental re-bake needs the same objects as the prior bake"
    );
    let total = objects.len();
    let page = prior.page_size;
    let mut atlas = prior.radiance.clone();

    for &i in changed {
        if i >= objects.len() {
            continue;
        }
        let (w, h, rad) = bake_one_object(&objects[i], passes, opts);
        blit_object(&mut atlas, page, &prior.placements[i], w, h, &rad);

        if progress(BakeProgress {
            object: i,
            total,
            stage: BakeStage::Baked,
        }) == BakeControl::Cancel
        {
            return None;
        }
    }

    progress(BakeProgress {
        object: total,
        total,
        stage: BakeStage::Packed,
    });

    Some(PreparedSceneBake {
        page_size: page,
        layers: prior.layers,
        radiance: atlas,
        placements: prior.placements.clone(),
    })
}

/// Bake a set of already-unwrapped objects into one shared lightmap atlas.
///
/// For each object: rasterise its texel G-buffer and solve its GI (both via
/// `passes`), denoise / stitch / dilate / encode, and reduce to a linear radiance
/// atlas (`E / pi`). Then pack every object into shared pages and blit each into
/// its rectangle. Returns the shared atlas plus one placement per object; feed
/// `placement.layer` + `placement.scale_bias` to `set_scene_lightmap`.
///
/// The unwrap-related options are ignored here (the caller has already unwrapped);
/// the packing options still apply.
pub fn bake_scene_prepared(
    objects: &[PreparedObject<'_>],
    passes: &mut dyn SceneBakePasses,
    opts: &SceneBakeOptions,
) -> PreparedSceneBake {
    bake_scene_prepared_with_progress(objects, passes, opts, &mut |_| BakeControl::Continue)
        .expect("a never-cancelling bake cannot be cancelled")
}

/// [`bake_scene_prepared`] with progress reporting and cancellation.
///
/// `progress` is called once per object as its bake finishes ([`BakeStage::Baked`])
/// and once at the end ([`BakeStage::Packed`]); returning [`BakeControl::Cancel`]
/// from it stops the bake and returns `None` (no partial atlas is packed). Drive a
/// progress bar from `object` / `total`, and wire a cancel button to the return
/// value.
pub fn bake_scene_prepared_with_progress(
    objects: &[PreparedObject<'_>],
    passes: &mut dyn SceneBakePasses,
    opts: &SceneBakeOptions,
    progress: &mut dyn FnMut(BakeProgress) -> BakeControl,
) -> Option<PreparedSceneBake> {
    let total = objects.len();

    // Per object: bake and reduce to a radiance atlas. (width, height, E/pi).
    let mut baked: Vec<(u32, u32, Vec<f32>)> = Vec::with_capacity(objects.len());
    for (i, obj) in objects.iter().enumerate() {
        baked.push(bake_one_object(obj, passes, opts));

        if progress(BakeProgress {
            object: i,
            total,
            stage: BakeStage::Baked,
        }) == BakeControl::Cancel
        {
            return None;
        }
    }

    // Pack every object's atlas into shared pages and blit each in.
    let items: Vec<SceneAtlasItem> = baked
        .iter()
        .map(|&(w, h, _)| SceneAtlasItem {
            width: w,
            height: h,
        })
        .collect();
    let layout = pack_scene_atlas(&items, opts.page_size, opts.padding);
    let page = layout.page_size;
    let mut atlas = vec![0.0f32; (page * page) as usize * 4 * layout.layers as usize];
    for (b, pl) in baked.iter().zip(layout.placements.iter()) {
        blit_object(&mut atlas, page, pl, b.0, b.1, &b.2);
    }

    // The bake is done; the return value of the final report is ignored (there is
    // nothing left to cancel).
    progress(BakeProgress {
        object: total,
        total,
        stage: BakeStage::Packed,
    });

    Some(PreparedSceneBake {
        page_size: page,
        layers: layout.layers,
        radiance: atlas,
        placements: layout.placements,
    })
}

/// Bake a whole scene into one shared lightmap atlas, unwrapping each object first.
///
/// Unwraps every object (xatlas), then runs [`bake_scene_prepared`] over the
/// results. The returned [`SceneBake`] carries the unwrapped geometry per object
/// (upload that, not the input mesh, so UV1 lines up) plus its atlas placement.
///
/// Each object is assumed to unwrap to a single atlas page; raise
/// `unwrap_resolution` (or lower `texels_per_unit`) if an object would spill.
pub fn bake_scene(
    objects: &[SceneBakeObject<'_>],
    passes: &mut dyn SceneBakePasses,
    opts: &SceneBakeOptions,
) -> SceneBake {
    bake_scene_with_progress(objects, passes, opts, &mut |_| BakeControl::Continue)
        .expect("a never-cancelling bake cannot be cancelled")
}

/// [`bake_scene`] with progress reporting and cancellation.
///
/// `progress` is called as each object finishes unwrapping ([`BakeStage::Unwrapped`]),
/// as each finishes its GI bake ([`BakeStage::Baked`]), and once when packing is done
/// ([`BakeStage::Packed`]). Returning [`BakeControl::Cancel`] stops the bake and
/// returns `None`; a cancel during unwrap avoids the GPU work entirely. Objects
/// unwrap several at a time, so their [`BakeStage::Unwrapped`] reports can arrive
/// out of object order; every other report is in order.
pub fn bake_scene_with_progress(
    objects: &[SceneBakeObject<'_>],
    passes: &mut dyn SceneBakePasses,
    opts: &SceneBakeOptions,
    progress: &mut dyn FnMut(BakeProgress) -> BakeControl,
) -> Option<SceneBake> {
    // Unwrap each object up front and keep the unwrapped geometry alive so the
    // prepared objects can borrow it.
    struct Un {
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        uv1: Vec<[f32; 2]>,
        indices: Vec<u32>,
        width: u32,
        height: u32,
        model: [[f32; 4]; 4],
    }
    let unwrap_opts = UnwrapOptions {
        resolution: opts.unwrap_resolution,
        texels_per_unit: opts.texels_per_unit,
        padding: opts.padding,
        ..Default::default()
    };
    let uns = unwrap_with_progress(objects, &unwrap_opts, progress)?
        .into_iter()
        .zip(objects)
        .map(|(un, obj)| Un {
            width: un.width,
            height: un.height,
            positions: un.positions,
            normals: un.normals,
            uv1: un.uv1,
            indices: un.indices,
            model: obj.model,
        })
        .collect::<Vec<_>>();

    let prepared: Vec<PreparedObject<'_>> = uns
        .iter()
        .map(|u| PreparedObject {
            positions: &u.positions,
            normals: &u.normals,
            uv1: &u.uv1,
            indices: &u.indices,
            width: u.width,
            height: u.height,
            model: u.model,
        })
        .collect();
    let packed = bake_scene_prepared_with_progress(&prepared, passes, opts, progress)?;

    let out_objects = uns
        .into_iter()
        .zip(packed.placements.iter())
        .map(|(u, pl)| BakedObject {
            positions: u.positions,
            normals: u.normals,
            indices: u.indices,
            uv1: u.uv1,
            layer: pl.layer,
            scale_bias: pl.scale_bias,
        })
        .collect();

    Some(SceneBake {
        page_size: packed.page_size,
        layers: packed.layers,
        radiance: packed.radiance,
        objects: out_objects,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mock passes: a fully covered G-buffer and a constant irradiance that grows
    /// per object, so each object's atlas carries a distinct value and the test can
    /// check that each landed in its own rectangle.
    struct MockPasses {
        next: f32,
    }
    impl SceneBakePasses for MockPasses {
        fn texel_gbuffer(
            &mut self,
            _geom: &BakeGeometry<'_>,
            width: u32,
            height: u32,
        ) -> TexelGbuffer {
            let n = (width * height) as usize;
            TexelGbuffer {
                width,
                height,
                world_pos: vec![[0.0, 0.0, 0.0, 1.0]; n],
                world_normal: vec![[0.0, 0.0, 1.0, 0.0]; n],
            }
        }
        fn solve_gi(&mut self, gbuffer: &TexelGbuffer) -> GiBake {
            // E = value * pi, so E / pi = value. Covered everywhere (w = 1).
            let value = self.next * std::f32::consts::PI;
            self.next += 1.0;
            let n = (gbuffer.width * gbuffer.height) as usize;
            let mut irr = vec![0.0f32; n * 4];
            for t in 0..n {
                irr[t * 4] = value;
                irr[t * 4 + 1] = value;
                irr[t * 4 + 2] = value;
                irr[t * 4 + 3] = 1.0;
            }
            GiBake { irradiance: irr }
        }
    }

    fn quad() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
        (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![[0.0, 0.0, 1.0]; 4],
            vec![0, 1, 2, 0, 2, 3],
        )
    }

    #[test]
    fn bakes_two_objects_into_one_shared_atlas() {
        let (p, n, i) = quad();
        let objects = vec![
            SceneBakeObject {
                positions: &p,
                normals: &n,
                indices: &i,
                model: glam_identity(),
            },
            SceneBakeObject {
                positions: &p,
                normals: &n,
                indices: &i,
                model: glam_identity(),
            },
        ];
        let mut passes = MockPasses { next: 1.0 };
        let bake = bake_scene(&objects, &mut passes, &SceneBakeOptions::default());

        assert_eq!(bake.objects.len(), 2);
        // Every object got a real unwrap (more vertices than the 4-vertex input is
        // possible, but at least the triangle count is preserved).
        for o in &bake.objects {
            assert_eq!(o.indices.len(), 6);
            assert!(!o.uv1.is_empty());
        }

        // Sample the shared atlas at each object's rectangle centre. Object 0 baked
        // value 1.0 (E/pi), object 1 baked 2.0, so a correct pack + blit puts 1.0 in
        // object 0's rect and 2.0 in object 1's.
        let page = bake.page_size;
        let sample = |o: &BakedObject| -> f32 {
            let u = 0.5 * o.scale_bias[0] + o.scale_bias[2];
            let v = 0.5 * o.scale_bias[1] + o.scale_bias[3];
            let x = ((u * page as f32) as u32).min(page - 1);
            let y = ((v * page as f32) as u32).min(page - 1);
            let idx = ((o.layer * page * page + y * page + x) * 4) as usize;
            bake.radiance[idx]
        };
        let v0 = sample(&bake.objects[0]);
        let v1 = sample(&bake.objects[1]);
        assert!(
            (v0 - 1.0).abs() < 0.2,
            "object 0 rect should read ~1.0, got {v0}"
        );
        assert!(
            (v1 - 2.0).abs() < 0.2,
            "object 1 rect should read ~2.0, got {v1}"
        );
    }

    fn glam_identity() -> [[f32; 4]; 4] {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    #[test]
    fn reports_progress_for_every_object_and_the_pack() {
        let (p, n, i) = quad();
        let obj = || SceneBakeObject {
            positions: &p,
            normals: &n,
            indices: &i,
            model: glam_identity(),
        };
        let objects = vec![obj(), obj(), obj()];
        let mut passes = MockPasses { next: 1.0 };

        let mut seen: Vec<(usize, BakeStage)> = Vec::new();
        let bake = bake_scene_with_progress(
            &objects,
            &mut passes,
            &SceneBakeOptions::default(),
            &mut |pr| {
                seen.push((pr.object, pr.stage));
                BakeControl::Continue
            },
        )
        .expect("not cancelled");

        assert_eq!(bake.objects.len(), 3);
        // Three unwraps, three bakes, one pack: 3 + 3 + 1 = 7 updates.
        assert_eq!(seen.len(), 7);
        assert_eq!(
            seen.iter()
                .filter(|(_, s)| *s == BakeStage::Unwrapped)
                .count(),
            3
        );
        assert_eq!(
            seen.iter().filter(|(_, s)| *s == BakeStage::Baked).count(),
            3
        );
        assert_eq!(seen.last(), Some(&(3, BakeStage::Packed)));
    }

    #[test]
    fn cancel_during_unwrap_stops_before_any_gpu_work() {
        let (p, n, i) = quad();
        let obj = || SceneBakeObject {
            positions: &p,
            normals: &n,
            indices: &i,
            model: glam_identity(),
        };
        let objects = vec![obj(), obj(), obj()];
        let mut passes = MockPasses { next: 1.0 };

        // Cancel as soon as the first object finishes unwrapping.
        let mut updates = 0usize;
        let out = bake_scene_with_progress(
            &objects,
            &mut passes,
            &SceneBakeOptions::default(),
            &mut |_| {
                updates += 1;
                BakeControl::Cancel
            },
        );

        assert!(out.is_none(), "a cancelled bake returns None");
        assert_eq!(
            updates, 1,
            "cancel on the first update should stop immediately"
        );
        // No object was baked, so the GI pass counter never advanced past its start.
        assert_eq!(
            passes.next, 1.0,
            "solve_gi must not have run after an unwrap cancel"
        );
    }

    /// A pre-unwrapped quad with a full-[0,1] UV1, for the prepared / incremental
    /// paths.
    fn prepared_quad() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![[0.0, 0.0, 1.0]; 4],
            vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            vec![0, 1, 2, 0, 2, 3],
        )
    }

    #[test]
    fn incremental_rebake_updates_only_changed_objects() {
        let (p, n, uv, i) = prepared_quad();
        let obj = || PreparedObject {
            positions: &p,
            normals: &n,
            uv1: &uv,
            indices: &i,
            width: 32,
            height: 32,
            model: glam_identity(),
        };
        let objects = vec![obj(), obj(), obj()];
        let opts = SceneBakeOptions::default();

        // First bake: MockPasses gives object 0 -> 1.0, object 1 -> 2.0, object 2 -> 3.0.
        let mut passes = MockPasses { next: 1.0 };
        let base = bake_scene_prepared(&objects, &mut passes, &opts);

        let page = base.page_size;
        let sample = |bake: &PreparedSceneBake, pl: &ScenePlacement| -> f32 {
            let x = pl.x + pl.width / 2;
            let y = pl.y + pl.height / 2;
            let idx = ((pl.layer * page * page + y * page + x) * 4) as usize;
            bake.radiance[idx]
        };
        let v0 = sample(&base, &base.placements[0]);
        let v2 = sample(&base, &base.placements[2]);
        assert!((v0 - 1.0).abs() < 0.2, "object 0 baked ~1.0, got {v0}");
        assert!((v2 - 3.0).abs() < 0.2, "object 2 baked ~3.0, got {v2}");

        // Re-bake only object 1 with a fresh pass that produces a distinct value.
        let mut passes2 = MockPasses { next: 9.0 };
        let re = rebake_scene_prepared(&base, &objects, &[1], &mut passes2, &opts);

        // The atlas layout is reused verbatim.
        assert_eq!(re.page_size, base.page_size);
        assert_eq!(re.layers, base.layers);
        assert_eq!(re.placements, base.placements);

        // Object 1 now carries the new value; objects 0 and 2 keep their prior
        // pixels bit-for-bit.
        let r1 = sample(&re, &re.placements[1]);
        assert!(
            (r1 - 9.0).abs() < 0.2,
            "object 1 should be re-baked to ~9.0, got {r1}"
        );
        assert_eq!(
            sample(&re, &re.placements[0]),
            v0,
            "unchanged object 0 must keep its pixels"
        );
        assert_eq!(
            sample(&re, &re.placements[2]),
            v2,
            "unchanged object 2 must keep its pixels"
        );
        // solve_gi ran exactly once (only the changed object).
        assert_eq!(passes2.next, 10.0);
    }

    #[test]
    fn incremental_rebake_can_cancel() {
        let (p, n, uv, i) = prepared_quad();
        let obj = || PreparedObject {
            positions: &p,
            normals: &n,
            uv1: &uv,
            indices: &i,
            width: 32,
            height: 32,
            model: glam_identity(),
        };
        let objects = vec![obj(), obj()];
        let opts = SceneBakeOptions::default();
        let mut passes = MockPasses { next: 1.0 };
        let base = bake_scene_prepared(&objects, &mut passes, &opts);

        let mut passes2 = MockPasses { next: 5.0 };
        let out = rebake_scene_prepared_with_progress(
            &base,
            &objects,
            &[0, 1],
            &mut passes2,
            &opts,
            &mut |_| BakeControl::Cancel,
        );
        assert!(out.is_none(), "a cancelled re-bake returns None");
    }
}
