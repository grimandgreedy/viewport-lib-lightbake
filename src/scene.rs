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

/// The two GPU passes a [`SceneBakeJob`] runs per object, started and then
/// polled so the job never waits on the GPU. One pass is in flight at a time:
/// the job starts a pass and polls it until it hands its result over, then
/// starts the next. Implement this rather than [`SceneBakePasses`] to bake
/// while an application keeps drawing.
pub trait SceneBakeJobPasses {
    /// Start rasterising one object's texel G-buffer at `width` x `height`.
    fn start_texel_gbuffer(&mut self, geom: &BakeGeometry<'_>, width: u32, height: u32);
    /// The G-buffer once it is ready, `None` until then. Called at least once
    /// per [`SceneBakeJob::step`] while the pass is in flight, so an
    /// implementation can submit more GPU work here.
    fn poll_texel_gbuffer(&mut self) -> Option<TexelGbuffer>;
    /// Start solving GI for one object's texels against the whole scene.
    fn start_solve_gi(&mut self, gbuffer: &TexelGbuffer);
    /// The solve once it is ready, `None` until then. Polled like
    /// [`poll_texel_gbuffer`](Self::poll_texel_gbuffer).
    fn poll_solve_gi(&mut self) -> Option<GiBake>;
}

/// [`SceneBakePasses`] as [`SceneBakeJobPasses`]: each pass runs to completion
/// when it is started.
struct BlockingPasses<'p> {
    passes: &'p mut dyn SceneBakePasses,
    gbuffer: Option<TexelGbuffer>,
    gi: Option<GiBake>,
}

impl SceneBakeJobPasses for BlockingPasses<'_> {
    fn start_texel_gbuffer(&mut self, geom: &BakeGeometry<'_>, width: u32, height: u32) {
        self.gbuffer = Some(self.passes.texel_gbuffer(geom, width, height));
    }
    fn poll_texel_gbuffer(&mut self) -> Option<TexelGbuffer> {
        self.gbuffer.take()
    }
    fn start_solve_gi(&mut self, gbuffer: &TexelGbuffer) {
        self.gi = Some(self.passes.solve_gi(gbuffer));
    }
    fn poll_solve_gi(&mut self) -> Option<GiBake> {
        self.gi.take()
    }
}

/// Knobs for [`bake_scene`].
pub struct SceneBakeOptions {
    /// Requested per-object unwrap atlas resolution (see [`UnwrapOptions::resolution`]).
    pub unwrap_resolution: u32,
    /// Per-object unwrap density (see [`UnwrapOptions::texels_per_unit`]). 0
    /// picks the highest density that fits one page.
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
    clean_object(obj, &gbuf, &gi, opts.denoise)
}

/// The CPU half of [`bake_one_object`]: denoise (optional), stitch chart
/// seams, dilate the gutter, encode, and reduce to `E / pi`.
fn clean_object(
    obj: &PreparedObject<'_>,
    gbuf: &TexelGbuffer,
    gi: &GiBake,
    denoise_on: bool,
) -> (u32, u32, Vec<f32>) {
    let inv_pi = 1.0 / std::f32::consts::PI;
    let (w, h) = (obj.width, obj.height);
    let raw: Vec<[f32; 4]> = gi
        .irradiance
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    let denoised = if denoise_on {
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
            normals: Some(obj.normals),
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
    // Each unwrap splits its own work too; share the threads out so the two
    // levels do not multiply.
    let budget = (crate::threads() / workers.max(1)).max(1);
    let run = |obj: &SceneBakeObject<'_>| crate::par::with_budget(budget, || run(obj));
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
/// `progress` is called once per object as its bake finishes ([`BakeStage::Baked`],
/// in object order) and once at the end ([`BakeStage::Packed`]); returning
/// [`BakeControl::Cancel`] from it stops the bake and returns `None` (no partial
/// atlas is packed). Drive a progress bar from `object` / `total`, and wire a
/// cancel button to the return value. Each object's cleanup runs on a thread of
/// its own while the next object's GPU passes run, so a cancel can come after
/// later objects have started.
///
/// This blocks until the bake is done. [`SceneBakeJob`] runs the same bake a
/// step at a time.
pub fn bake_scene_prepared_with_progress(
    objects: &[PreparedObject<'_>],
    passes: &mut dyn SceneBakePasses,
    opts: &SceneBakeOptions,
    progress: &mut dyn FnMut(BakeProgress) -> BakeControl,
) -> Option<PreparedSceneBake> {
    let total = objects.len();
    let mut job = SceneBakeJob::new(objects, opts);
    let mut blocking = BlockingPasses {
        passes,
        gbuffer: None,
        gi: None,
    };
    // Report objects in order as their cleanup lands; a later object can
    // finish first when cleanups run on several threads.
    let mut reported = 0;
    loop {
        let (_, done) = job.advance(&mut blocking, true);
        while reported < total && job.baked[reported] {
            if progress(BakeProgress {
                object: reported,
                total,
                stage: BakeStage::Baked,
            }) == BakeControl::Cancel
            {
                return None;
            }
            reported += 1;
        }
        if let Some(bake) = done {
            // The bake is done; the return value of the final report is
            // ignored (there is nothing left to cancel).
            progress(BakeProgress {
                object: total,
                total,
                stage: BakeStage::Packed,
            });
            return Some(bake);
        }
    }
}

/// One object a [`SceneBakeJob`] owns a copy of.
struct JobObject {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uv1: Vec<[f32; 2]>,
    indices: Vec<u32>,
    width: u32,
    height: u32,
    model: [[f32; 4]; 4],
}

impl JobObject {
    fn prepared(&self) -> PreparedObject<'_> {
        PreparedObject {
            positions: &self.positions,
            normals: &self.normals,
            uv1: &self.uv1,
            indices: &self.indices,
            width: self.width,
            height: self.height,
            model: self.model,
        }
    }
}

/// An object's cleaned radiance atlas: width, height, `E / pi`.
type Cleaned = (u32, u32, Vec<f32>);

enum JobGpu {
    Idle,
    Gbuffer(usize),
    Solve(usize, TexelGbuffer),
}

/// A [`bake_scene_prepared`] an application advances a step at a time, so it
/// can keep drawing while it bakes.
///
/// Each [`step`](Self::step) moves the GPU passes on as far as they go
/// without waiting and collects finished cleanups. Each object's CPU cleanup
/// (denoise, stitch, dilate, encode) goes to a fixed set of worker threads (as
/// many as [`crate::threads`]) while the GPU starts the next object, or runs on
/// the stepping thread where there are no threads ([`crate::threads`] is 1).
/// When a couple of cleanups per worker are already waiting, the job stops
/// starting GPU passes until they drain, so a fast GPU cannot fill memory with
/// queued results. The atlas layout is fixed when the job is created (every
/// object's atlas size is known then), so [`placements`](Self::placements) can
/// be bound before the bake finishes, and each object is copied into its
/// rectangle as soon as its cleanup lands rather than held until the end. The
/// result is the one [`bake_scene_prepared`] gives for the same objects and
/// passes. The job owns copies of the objects; dropping it abandons the bake.
pub struct SceneBakeJob {
    objects: Vec<std::sync::Arc<JobObject>>,
    denoise: bool,
    /// Where each object lands, fixed up front from the objects' atlas sizes.
    layout: crate::SceneAtlasLayout,
    /// The shared page array, filled object by object as cleanups land.
    atlas: Vec<f32>,
    /// The next object whose GPU passes have not started.
    next: usize,
    gpu: JobGpu,
    traced: usize,
    /// Which objects are baked (copied into the atlas).
    baked: Vec<bool>,
    cleaned_count: usize,
    tx: std::sync::mpsc::Sender<(usize, Cleaned)>,
    rx: std::sync::mpsc::Receiver<(usize, Cleaned)>,
    /// Cleanup workers, started with the first cleanup.
    pool: Option<CleanupPool>,
    finished: bool,
}

/// One object's cleanup, queued for a worker.
type CleanupWork = (usize, std::sync::Arc<JobObject>, TexelGbuffer, GiBake, bool);

/// A fixed set of cleanup workers fed from one queue. Dropping it closes the
/// queue; each worker finishes the object it holds and exits.
struct CleanupPool {
    work: std::sync::mpsc::Sender<CleanupWork>,
    workers: usize,
}

impl CleanupPool {
    fn new(workers: usize, done: std::sync::mpsc::Sender<(usize, Cleaned)>) -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};
        let (work, queue) = std::sync::mpsc::channel::<CleanupWork>();
        let queue = Arc::new(Mutex::new(queue));
        let busy = Arc::new(AtomicUsize::new(0));
        for _ in 0..workers {
            let (queue, busy, done) = (Arc::clone(&queue), Arc::clone(&busy), done.clone());
            std::thread::spawn(move || {
                loop {
                    let next = queue.lock().unwrap().recv();
                    let Ok((i, obj, gbuf, gi, denoise_on)) = next else {
                        break;
                    };
                    // Share the cores among the cleanups running now: many
                    // small objects each run on one thread, a lone large one
                    // gets them all.
                    let running = busy.fetch_add(1, Ordering::Relaxed) + 1;
                    let budget = (crate::threads() / running).max(1);
                    let cleaned = crate::par::with_budget(budget, || {
                        clean_object(&obj.prepared(), &gbuf, &gi, denoise_on)
                    });
                    busy.fetch_sub(1, Ordering::Relaxed);
                    // The job may have been dropped meanwhile; the result goes
                    // with it.
                    if done.send((i, cleaned)).is_err() {
                        break;
                    }
                }
            });
        }
        CleanupPool { work, workers }
    }
}

impl SceneBakeJob {
    /// A bake of `objects` with `opts`; nothing runs until the first step.
    pub fn new(objects: &[PreparedObject<'_>], opts: &SceneBakeOptions) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        let items: Vec<SceneAtlasItem> = objects
            .iter()
            .map(|o| SceneAtlasItem {
                width: o.width,
                height: o.height,
            })
            .collect();
        let layout = pack_scene_atlas(&items, opts.page_size, opts.padding);
        let page = layout.page_size as usize;
        // Zero-filled, so the OS hands pages over only as objects are written.
        let atlas = vec![0.0f32; page * page * 4 * layout.layers as usize];
        SceneBakeJob {
            objects: objects
                .iter()
                .map(|o| {
                    std::sync::Arc::new(JobObject {
                        positions: o.positions.to_vec(),
                        normals: o.normals.to_vec(),
                        uv1: o.uv1.to_vec(),
                        indices: o.indices.to_vec(),
                        width: o.width,
                        height: o.height,
                        model: o.model,
                    })
                })
                .collect(),
            denoise: opts.denoise,
            layout,
            atlas,
            next: 0,
            gpu: JobGpu::Idle,
            traced: 0,
            baked: vec![false; objects.len()],
            cleaned_count: 0,
            tx,
            rx,
            pool: None,
            finished: false,
        }
    }

    /// Cleanups handed out and not yet collected.
    fn in_flight(&self) -> usize {
        self.traced - self.cleaned_count
    }

    /// The most cleanups allowed in flight before the job stops starting GPU
    /// passes: a couple per worker, so workers never wait for work but a fast
    /// GPU cannot queue up the whole scene's G-buffers and solves in memory.
    fn max_in_flight(&self) -> usize {
        let workers = self.pool.as_ref().map_or(crate::threads(), |p| p.workers);
        2 * workers.max(1)
    }

    /// Objects in the bake.
    pub fn total(&self) -> usize {
        self.objects.len()
    }

    /// Objects whose GPU passes have finished.
    pub fn objects_traced(&self) -> usize {
        self.traced
    }

    /// Objects whose cleanup has finished too.
    pub fn objects_baked(&self) -> usize {
        self.cleaned_count
    }

    /// Where each object lands in the shared atlas, in input order. Fixed when
    /// the job is created, so objects can be bound with `set_scene_lightmap`
    /// before the bake finishes; the finished [`PreparedSceneBake`] carries the
    /// same placements.
    pub fn placements(&self) -> &[ScenePlacement] {
        &self.layout.placements
    }

    /// Width and height of each atlas page, in texels.
    pub fn page_size(&self) -> u32 {
        self.layout.page_size
    }

    /// Number of atlas pages (array layers).
    pub fn layers(&self) -> u32 {
        self.layout.layers
    }

    /// Advance as far as possible without waiting. Returns the packed atlas
    /// the first time it is called after every object is baked; `None` before
    /// that, and after it has been handed over.
    pub fn step(&mut self, passes: &mut dyn SceneBakeJobPasses) -> Option<PreparedSceneBake> {
        loop {
            let (moved, done) = self.advance(passes, false);
            if done.is_some() || !moved {
                return done;
            }
        }
    }

    /// One pass over the state: poll or start the GPU pass, then collect
    /// finished cleanups. With `block`, wait for a cleanup when that is all
    /// that is left. Returns whether anything moved, and the atlas once done.
    fn advance(
        &mut self,
        passes: &mut dyn SceneBakeJobPasses,
        block: bool,
    ) -> (bool, Option<PreparedSceneBake>) {
        if self.finished {
            return (false, None);
        }
        let mut moved = false;
        match std::mem::replace(&mut self.gpu, JobGpu::Idle) {
            JobGpu::Idle => {
                if self.next < self.objects.len() && self.in_flight() < self.max_in_flight() {
                    let obj = &self.objects[self.next];
                    passes.start_texel_gbuffer(
                        &BakeGeometry {
                            positions: &obj.positions,
                            normals: &obj.normals,
                            uv1: &obj.uv1,
                            indices: &obj.indices,
                            model: obj.model,
                        },
                        obj.width,
                        obj.height,
                    );
                    self.gpu = JobGpu::Gbuffer(self.next);
                    self.next += 1;
                    moved = true;
                }
            }
            JobGpu::Gbuffer(i) => match passes.poll_texel_gbuffer() {
                Some(gbuf) => {
                    passes.start_solve_gi(&gbuf);
                    self.gpu = JobGpu::Solve(i, gbuf);
                    moved = true;
                }
                None => self.gpu = JobGpu::Gbuffer(i),
            },
            JobGpu::Solve(i, gbuf) => match passes.poll_solve_gi() {
                Some(gi) => {
                    self.traced += 1;
                    self.clean(i, gbuf, gi);
                    moved = true;
                }
                None => self.gpu = JobGpu::Solve(i, gbuf),
            },
        }

        let gpu_done = matches!(self.gpu, JobGpu::Idle) && self.next == self.objects.len();
        // Blocking: nothing moved, so the GPU side is waiting on cleanups (all
        // passes done, or the in-flight cap reached). Wait for one.
        if !moved && block && self.in_flight() > 0 {
            if let Ok((i, c)) = self.rx.recv() {
                self.store(i, c);
                moved = true;
            }
        }
        while let Ok((i, c)) = self.rx.try_recv() {
            self.store(i, c);
            moved = true;
        }
        if self.cleaned_count == self.objects.len() && gpu_done {
            self.finished = true;
            return (true, Some(self.pack()));
        }
        (moved, None)
    }

    fn clean(&mut self, i: usize, gbuf: TexelGbuffer, gi: GiBake) {
        let obj = std::sync::Arc::clone(&self.objects[i]);
        let threads = crate::threads();
        if threads <= 1 {
            let cleaned = clean_object(&obj.prepared(), &gbuf, &gi, self.denoise);
            let _ = self.tx.send((i, cleaned));
            return;
        }
        let pool = self
            .pool
            .get_or_insert_with(|| CleanupPool::new(threads, self.tx.clone()));
        pool.work
            .send((i, obj, gbuf, gi, self.denoise))
            .expect("cleanup workers outlive the job's queue");
    }

    /// Copy a cleaned object into its rectangle and let its atlas go.
    fn store(&mut self, i: usize, cleaned: Cleaned) {
        if self.baked[i] {
            return;
        }
        let (w, h, radiance) = cleaned;
        let page = self.layout.page_size;
        blit_object(
            &mut self.atlas,
            page,
            &self.layout.placements[i],
            w,
            h,
            &radiance,
        );
        self.baked[i] = true;
        self.cleaned_count += 1;
    }

    /// Hand over the filled atlas and its layout.
    fn pack(&mut self) -> PreparedSceneBake {
        PreparedSceneBake {
            page_size: self.layout.page_size,
            layers: self.layout.layers,
            radiance: std::mem::take(&mut self.atlas),
            placements: self.layout.placements.clone(),
        }
    }
}

/// Bake a whole scene into one shared lightmap atlas, unwrapping each object first.
///
/// Unwraps every object ([`unwrap`]), then runs [`bake_scene_prepared`] over the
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

    /// [`MockPasses`] behind the polled interface, each pass taking a few polls
    /// to land, the way a GPU readback does.
    struct SlowPasses {
        inner: MockPasses,
        gbuffer: Option<(u32, TexelGbuffer)>,
        gi: Option<(u32, GiBake)>,
        polls: u32,
    }
    impl SceneBakeJobPasses for SlowPasses {
        fn start_texel_gbuffer(&mut self, geom: &BakeGeometry<'_>, width: u32, height: u32) {
            self.gbuffer = Some((2, self.inner.texel_gbuffer(geom, width, height)));
        }
        fn poll_texel_gbuffer(&mut self) -> Option<TexelGbuffer> {
            self.polls += 1;
            match self.gbuffer.take() {
                Some((0, g)) => Some(g),
                Some((n, g)) => {
                    self.gbuffer = Some((n - 1, g));
                    None
                }
                None => None,
            }
        }
        fn start_solve_gi(&mut self, gbuffer: &TexelGbuffer) {
            self.gi = Some((3, self.inner.solve_gi(gbuffer)));
        }
        fn poll_solve_gi(&mut self) -> Option<GiBake> {
            self.polls += 1;
            match self.gi.take() {
                Some((0, g)) => Some(g),
                Some((n, g)) => {
                    self.gi = Some((n - 1, g));
                    None
                }
                None => None,
            }
        }
    }

    #[test]
    fn a_stepped_job_gives_the_blocking_bake() {
        let (p, n, uv, i) = prepared_quad();
        let obj = |w| PreparedObject {
            positions: &p,
            normals: &n,
            uv1: &uv,
            indices: &i,
            width: w,
            height: 32,
            model: glam_identity(),
        };
        let objects = vec![obj(32), obj(48), obj(24)];
        let opts = SceneBakeOptions::default();
        let blocking = bake_scene_prepared(&objects, &mut MockPasses { next: 1.0 }, &opts);

        let mut job = SceneBakeJob::new(&objects, &opts);
        assert_eq!(job.total(), 3);
        let mut passes = SlowPasses {
            inner: MockPasses { next: 1.0 },
            gbuffer: None,
            gi: None,
            polls: 0,
        };
        let mut steps = 0;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let stepped = loop {
            steps += 1;
            assert!(
                std::time::Instant::now() < deadline,
                "the job never finished"
            );
            if let Some(bake) = job.step(&mut passes) {
                break bake;
            }
            // The cleanups run on their own threads; let them.
            std::thread::yield_now();
        };
        assert!(
            job.step(&mut passes).is_none(),
            "the atlas is handed over once"
        );
        assert_eq!(job.objects_traced(), 3);
        assert_eq!(job.objects_baked(), 3);
        assert!(steps > 3, "a slow pass takes several steps");
        assert_eq!(stepped.placements, blocking.placements);
        assert_eq!(stepped.radiance, blocking.radiance);
    }

    #[test]
    fn prepared_progress_reports_objects_in_order() {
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
        let objects = vec![obj(), obj(), obj(), obj()];
        let mut seen = Vec::new();
        bake_scene_prepared_with_progress(
            &objects,
            &mut MockPasses { next: 1.0 },
            &SceneBakeOptions::default(),
            &mut |pr| {
                seen.push((pr.object, pr.stage));
                BakeControl::Continue
            },
        )
        .expect("not cancelled");
        assert_eq!(
            seen,
            vec![
                (0, BakeStage::Baked),
                (1, BakeStage::Baked),
                (2, BakeStage::Baked),
                (3, BakeStage::Baked),
                (4, BakeStage::Packed),
            ]
        );
    }

    #[test]
    fn a_dropped_job_stops_quietly() {
        let (p, n, uv, i) = prepared_quad();
        let obj = || PreparedObject {
            positions: &p,
            normals: &n,
            uv1: &uv,
            indices: &i,
            width: 64,
            height: 64,
            model: glam_identity(),
        };
        let objects = vec![obj(), obj()];
        let mut job = SceneBakeJob::new(&objects, &SceneBakeOptions::default());
        let mut passes = SlowPasses {
            inner: MockPasses { next: 1.0 },
            gbuffer: None,
            gi: None,
            polls: 0,
        };
        // Far enough that the first object's cleanup has been handed to a
        // thread, not far enough to finish.
        while job.objects_traced() == 0 {
            assert!(job.step(&mut passes).is_none());
        }
        drop(job);
        // The cleanup thread finishes into a closed channel; give it the time.
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    #[test]
    fn job_placements_are_known_before_the_bake() {
        let (p, n, uv, i) = prepared_quad();
        let objects: Vec<PreparedObject> = [(64, 64), (32, 48), (96, 16)]
            .iter()
            .map(|&(w, h)| PreparedObject {
                positions: &p,
                normals: &n,
                uv1: &uv,
                indices: &i,
                width: w,
                height: h,
                model: glam_identity(),
            })
            .collect();
        let opts = SceneBakeOptions {
            page_size: 128,
            ..Default::default()
        };
        let mut job = SceneBakeJob::new(&objects, &opts);
        let early = job.placements().to_vec();
        let (page, layers) = (job.page_size(), job.layers());
        assert_eq!(early.len(), objects.len());
        let mut passes = SlowPasses {
            inner: MockPasses { next: 1.0 },
            gbuffer: None,
            gi: None,
            polls: 0,
        };
        let bake = loop {
            if let Some(b) = job.step(&mut passes) {
                break b;
            }
        };
        assert_eq!(bake.placements, early);
        assert_eq!((bake.page_size, bake.layers), (page, layers));
        // Each object's rectangle holds its own constant radiance (the mock
        // solve bakes object k at k + 1), so every object was copied in.
        for (k, pl) in bake.placements.iter().enumerate() {
            let at = |x: u32, y: u32| {
                let t = ((pl.layer * page * page) + (pl.y + y) * page + (pl.x + x)) as usize * 4;
                bake.radiance[t]
            };
            assert!((at(0, 0) - (k as f32 + 1.0)).abs() < 1e-4, "object {k}");
            assert!((at(pl.width - 1, pl.height - 1) - (k as f32 + 1.0)).abs() < 1e-4);
        }
    }
}
