//! End-to-end lightmap bake: unwrap -> texel G-buffer -> GI solve -> denoise ->
//! encode.
//!
//! Runs the whole offline pipeline on a floor mesh: unwrap it to UV1 (this
//! crate), rasterise its texel G-buffer and path-trace a directional GI bake
//! (viewport-lib), then guided-denoise the noisy atlas and encode it into the
//! neutral directional lightmap. A cube floating over the floor casts a shadow,
//! so the atlas shows the shadow in UV space.
//!
//! Run:
//!   cargo run --release --example lightmap_bake
//!
//! Writes `lightmap_raw.ppm` (the noisy bake), `lightmap_clean.ppm` (after
//! denoise + dilation), and `lightmap_mask.ppm` (texel coverage), and prints
//! per-stage stats.

use glam::{Mat4, Vec3};
use std::io::Write;
use viewport_lib::bake::{TexelGeometry, rasterize_texel_gbuffer};
use viewport_lib::raytrace::{
    RtLight, RtMaterial, RtScene, RtSettings, TexelSurfaces, bake_lightmap_directional,
};
use viewport_lib_io::LightmapEncoding;
use viewport_lib_lightbake::denoise::{DenoiseParams, clean};
use viewport_lib_lightbake::encode::{Encoding, encode};
use viewport_lib_lightbake::{UnwrapInput, UnwrapOptions, unwrap};

const ATLAS: u32 = 256;

fn main() {
    // A flat floor (Z-up) subdivided into a grid so it has real geometry to
    // unwrap and enough texels to show a shadow.
    let (positions, normals, indices) = grid_floor(4.0, 16);
    println!(
        "floor mesh: {} vertices, {} triangles",
        positions.len(),
        indices.len() / 3
    );

    // 1. Unwrap: unique UV1 packed into an atlas (this crate).
    let unwrapped = unwrap(
        &UnwrapInput {
            positions: &positions,
            normals: Some(&normals),
            indices: &indices,
        },
        &UnwrapOptions {
            resolution: ATLAS,
            ..Default::default()
        },
    )
    .expect("unwrap");
    println!(
        "unwrap: {}x{} atlas, {} charts, {} pages, {} output vertices",
        unwrapped.width,
        unwrapped.height,
        unwrapped.chart_count,
        unwrapped.atlas_count,
        unwrapped.positions.len()
    );

    let (device, queue) = match device_queue() {
        Some(dq) => dq,
        None => {
            eprintln!("no GPU adapter; cannot run the bake");
            return;
        }
    };

    // 2. Texel G-buffer: rasterise the unwrapped mesh into atlas space to get
    //    the world position and normal behind every texel (viewport-lib).
    let gbuf = rasterize_texel_gbuffer(
        &device,
        &queue,
        &TexelGeometry {
            positions: &unwrapped.positions,
            normals: &unwrapped.normals,
            uv1: &unwrapped.uv1,
            indices: &unwrapped.indices,
            model: Mat4::IDENTITY,
        },
        unwrapped.width,
        unwrapped.height,
    );
    println!(
        "texel G-buffer: {} / {} texels covered",
        gbuf.covered_count(),
        gbuf.width * gbuf.height
    );

    // 3. GI solve: the scene is the same floor plus a floating occluder cube and
    //    a directional light. Baking shoots the hemisphere from each texel's
    //    surface point, so the cube's shadow lands in the floor's atlas.
    let mut scene = RtScene::new();
    scene.set_sky([0.05, 0.05, 0.08], [0.02, 0.02, 0.02]);
    scene.add_mesh(
        &to_vec3(&positions),
        &indices,
        Some(&to_vec3(&normals)),
        RtMaterial {
            base_colour: viewport_lib::Colour::srgb_rgb(0.7, 0.7, 0.7),
            ..RtMaterial::default()
        },
    );
    add_cube(&mut scene, Vec3::new(0.0, 0.0, 1.5), 0.8);
    scene.add_light(RtLight::Directional {
        direction: Vec3::new(0.3, 0.2, 1.0).normalize().to_array(),
        colour: viewport_lib::Colour::linear_rgb(3.0, 3.0, 2.8),
    });

    let surfaces = TexelSurfaces {
        width: gbuf.width,
        height: gbuf.height,
        world_pos: &gbuf.world_pos,
        world_normal: &gbuf.world_normal,
    };
    // A low sample count on purpose, so the noise the denoiser removes is visible
    // in the raw-vs-clean comparison.
    let bake = bake_lightmap_directional(
        &device,
        &queue,
        &scene,
        &surfaces,
        &RtSettings {
            samples: 48,
            max_bounces: 4,
            denoise: false,
            seed: 0,
        },
    );
    let (mean, peak) = irradiance_stats(&bake.irradiance);
    println!(
        "bake: {} spp, mean irradiance {mean:.3}, peak {peak:.3}",
        48
    );

    // 4. Clean the noisy atlas: guided denoise plus chart-edge dilation.
    let raw = to_rgba4(&bake.irradiance);
    let cleaned = clean(
        &raw,
        &gbuf.world_pos,
        &gbuf.world_normal,
        bake.width,
        bake.height,
        &DenoiseParams::default(),
        3,
    );

    // 5. Encode into the neutral directional lightmap.
    let dir = to_rgba4(&bake.direction);
    let lightmap = encode(
        bake.width,
        bake.height,
        &cleaned,
        Some(&dir),
        &gbuf.world_normal,
        Encoding::DominantDirection,
    );
    let mean_directionality = match &lightmap.encoding {
        LightmapEncoding::DominantDirection { direction, .. } => {
            let (mut s, mut n) = (0.0f64, 0u64);
            for d in direction {
                if d[3] > 0.0 {
                    s += d[3] as f64;
                    n += 1;
                }
            }
            if n > 0 { s / n as f64 } else { 0.0 }
        }
        _ => 0.0,
    };
    println!(
        "encoded {} lightmap ({}x{}), mean directionality {mean_directionality:.3}",
        match lightmap.encoding {
            LightmapEncoding::DominantDirection { .. } => "dominant-direction",
            LightmapEncoding::NonDirectional { .. } => "non-directional",
        },
        lightmap.width,
        lightmap.height,
    );
    assert!(lightmap.is_well_formed());

    write_ppm_tonemapped(
        "lightmap_raw.ppm",
        &bake.irradiance,
        bake.width,
        bake.height,
    );
    write_ppm_tonemapped_rgba4("lightmap_clean.ppm", &cleaned, bake.width, bake.height);
    write_ppm_mask(
        "lightmap_mask.ppm",
        &bake.irradiance,
        bake.width,
        bake.height,
    );
    println!("wrote lightmap_raw.ppm, lightmap_clean.ppm, and lightmap_mask.ppm");
}

/// Reinterpret a row-major RGBA f32 slice as `[f32; 4]` texels.
fn to_rgba4(rgba: &[f32]) -> Vec<[f32; 4]> {
    rgba.chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect()
}

/// A flat grid on z=0 spanning [-half, half] in x and y, `n` cells per side,
/// facing up (+Z). Returns positions, normals, and triangle indices.
fn grid_floor(half: f32, n: u32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let verts = n + 1;
    for j in 0..verts {
        for i in 0..verts {
            let u = i as f32 / n as f32;
            let v = j as f32 / n as f32;
            positions.push([-half + 2.0 * half * u, -half + 2.0 * half * v, 0.0]);
            normals.push([0.0, 0.0, 1.0]);
        }
    }
    let mut indices = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = j * verts + i;
            let b = a + 1;
            let c = a + verts;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    (positions, normals, indices)
}

/// Add an axis-aligned cube of side `size` centred at `centre` to the scene as
/// an opaque occluder.
fn add_cube(scene: &mut RtScene, centre: Vec3, size: f32) {
    let h = size * 0.5;
    let c = centre;
    // Eight corners.
    let v = [
        c + Vec3::new(-h, -h, -h),
        c + Vec3::new(h, -h, -h),
        c + Vec3::new(h, h, -h),
        c + Vec3::new(-h, h, -h),
        c + Vec3::new(-h, -h, h),
        c + Vec3::new(h, -h, h),
        c + Vec3::new(h, h, h),
        c + Vec3::new(-h, h, h),
    ];
    // Faces as quads (outward winding), expanded to triangles.
    let quads = [
        [0, 3, 2, 1], // -Z
        [4, 5, 6, 7], // +Z
        [0, 1, 5, 4], // -Y
        [2, 3, 7, 6], // +Y
        [1, 2, 6, 5], // +X
        [0, 4, 7, 3], // -X
    ];
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for q in quads {
        let base = positions.len() as u32;
        for &k in &q {
            positions.push(v[k]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    scene.add_mesh(&positions, &indices, None, RtMaterial::default());
}

fn to_vec3(p: &[[f32; 3]]) -> Vec<Vec3> {
    p.iter().map(|a| Vec3::from_array(*a)).collect()
}

fn device_queue() -> Option<(viewport_lib::gpu::Device, viewport_lib::gpu::Queue)> {
    let instance = viewport_lib::gpu::default_instance();
    let adapter = pollster::block_on(instance.request_adapter(
        &viewport_lib::gpu::RequestAdapterOptions {
            power_preference: viewport_lib::gpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        },
    ))
    .ok()?;
    let (device, queue) =
        pollster::block_on(adapter.request_device(&viewport_lib::gpu::DeviceDescriptor::default()))
            .ok()?;
    Some((device, queue))
}

fn irradiance_stats(rgba: &[f32]) -> (f32, f32) {
    let mut sum = 0.0f64;
    let mut n = 0u64;
    let mut peak = 0.0f32;
    for px in rgba.chunks_exact(4) {
        if px[3] > 0.5 {
            let l = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            sum += l as f64;
            peak = peak.max(l);
            n += 1;
        }
    }
    if n == 0 {
        return (0.0, 0.0);
    }
    ((sum / n as f64) as f32, peak)
}

/// Reinhard tonemap + gamma to an 8-bit PPM. Empty texels are magenta so the
/// atlas layout (charts vs gutter) is visible.
fn write_ppm_tonemapped(path: &str, rgba: &[f32], w: u32, h: u32) {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for px in rgba.chunks_exact(4) {
        if px[3] <= 0.5 {
            out.extend_from_slice(&[64, 0, 64]);
            continue;
        }
        for c in &px[..3] {
            let m = c / (1.0 + c);
            let g = m.powf(1.0 / 2.2).clamp(0.0, 1.0);
            out.push((g * 255.0) as u8);
        }
    }
    write_ppm(path, &out, w, h);
}

/// Reinhard tonemap + gamma of an `[f32; 4]` atlas (same as
/// [`write_ppm_tonemapped`] but for the denoise/encode side's texel layout).
fn write_ppm_tonemapped_rgba4(path: &str, atlas: &[[f32; 4]], w: u32, h: u32) {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for px in atlas {
        if px[3] <= 0.5 {
            out.extend_from_slice(&[64, 0, 64]);
            continue;
        }
        for c in &px[..3] {
            let m = c / (1.0 + c);
            let g = m.powf(1.0 / 2.2).clamp(0.0, 1.0);
            out.push((g * 255.0) as u8);
        }
    }
    write_ppm(path, &out, w, h);
}

/// Coverage mask: white where a texel was baked, black where empty.
fn write_ppm_mask(path: &str, rgba: &[f32], w: u32, h: u32) {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for px in rgba.chunks_exact(4) {
        let v = if px[3] > 0.5 { 255 } else { 0 };
        out.extend_from_slice(&[v, v, v]);
    }
    write_ppm(path, &out, w, h);
}

fn write_ppm(path: &str, rgb: &[u8], w: u32, h: u32) {
    let mut f = std::fs::File::create(path).expect("create ppm");
    write!(f, "P6\n{w} {h}\n255\n").expect("ppm header");
    f.write_all(rgb).expect("ppm body");
}
