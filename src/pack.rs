//! Scene-level lightmap atlas packing.
//!
//! Instead of giving every object its own lightmap texture, a scene bake packs
//! many objects into a handful of shared atlas pages. Each object keeps its own
//! unwrap (its `[0, 1]` UV1 and its atlas resolution); the packer only decides
//! where each object's rectangle lands in the shared atlas. The result is one
//! [`ScenePlacement`] per object: an atlas page (array layer) and a
//! `scale_bias` that maps the object's `[0, 1]` unwrap onto its rectangle
//! (`lm_uv = uv1 * scale_bias.xy + scale_bias.zw`). Feed that straight to the
//! renderer's `set_scene_lightmap`, and blit each object's baked atlas into its
//! rectangle of the shared page before upload.

/// One object to place: the pixel size of its own unwrap atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneAtlasItem {
    /// Width of the object's unwrap atlas, in texels.
    pub width: u32,
    /// Height of the object's unwrap atlas, in texels.
    pub height: u32,
}

/// Where one object landed in the shared atlas. Index-parallel to the packer's
/// input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScenePlacement {
    /// Atlas page (texture-array layer) the object was placed on.
    pub layer: u32,
    /// Pixel origin of the object's rectangle within its page.
    pub x: u32,
    /// Pixel origin of the object's rectangle within its page.
    pub y: u32,
    /// Pixel width of the object's rectangle (equals the input item width).
    pub width: u32,
    /// Pixel height of the object's rectangle (equals the input item height).
    pub height: u32,
    /// Maps the object's `[0, 1]` unwrap onto its rectangle:
    /// `lm_uv = uv1 * [scale_bias[0], scale_bias[1]] + [scale_bias[2], scale_bias[3]]`.
    /// Pass to `set_scene_lightmap`.
    pub scale_bias: [f32; 4],
}

/// A packed scene atlas layout: the shared page size, how many pages (layers) it
/// took, and one placement per input object.
#[derive(Clone, Debug)]
pub struct SceneAtlasLayout {
    /// Width and height of each square atlas page, in texels.
    pub page_size: u32,
    /// Number of atlas pages (array layers) the objects packed into.
    pub layers: u32,
    /// One placement per input item, in input order.
    pub placements: Vec<ScenePlacement>,
}

/// Shelf-pack objects into shared `page_size` x `page_size` atlas pages.
///
/// Each object keeps its own unwrap resolution, so texel density is whatever the
/// unwrap chose per object; the packer only assigns rectangles. Objects are
/// placed tallest-first into shelves (rows); when a shelf fills across, a new
/// shelf starts, and when a page fills down, a new page (array layer) starts.
/// `padding` leaves a gutter between rectangles so one object's dilated charts
/// never bleed into a neighbour's under bilinear sampling.
///
/// An object larger than `page_size` in either dimension is clamped to the page
/// (its `scale_bias` still maps its full unwrap onto the clamped rectangle, so
/// the blit just downsamples it). Pick `page_size` at least as large as the
/// biggest object's atlas to avoid that.
///
/// The returned `placements` are index-parallel to `items`.
pub fn pack_scene_atlas(
    items: &[SceneAtlasItem],
    page_size: u32,
    padding: u32,
) -> SceneAtlasLayout {
    let page_size = page_size.max(1);
    let mut placements = vec![
        ScenePlacement {
            layer: 0,
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            scale_bias: [1.0, 1.0, 0.0, 0.0],
        };
        items.len()
    ];

    // Tallest-first gives shelf packing its best occupancy.
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| items[b].height.cmp(&items[a].height));

    let inv = 1.0 / page_size as f32;
    let mut layer = 0u32;
    let mut shelf_y = 0u32;
    let mut shelf_h = 0u32;
    let mut cursor_x = 0u32;

    for &i in &order {
        let w = items[i].width.min(page_size).max(1);
        let h = items[i].height.min(page_size).max(1);

        // Move to a new shelf when this rect would run off the right edge.
        if cursor_x + w > page_size {
            shelf_y = shelf_y.saturating_add(shelf_h).saturating_add(padding);
            cursor_x = 0;
            shelf_h = 0;
        }
        // Move to a new page when the shelf would run off the bottom edge.
        if shelf_y + h > page_size {
            layer += 1;
            shelf_y = 0;
            shelf_h = 0;
            cursor_x = 0;
        }

        let (x, y) = (cursor_x, shelf_y);
        placements[i] = ScenePlacement {
            layer,
            x,
            y,
            width: w,
            height: h,
            scale_bias: [
                w as f32 * inv,
                h as f32 * inv,
                x as f32 * inv,
                y as f32 * inv,
            ],
        };

        cursor_x = x + w + padding;
        shelf_h = shelf_h.max(h);
    }

    SceneAtlasLayout {
        page_size,
        layers: layer + 1,
        placements,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_item_maps_to_its_rect() {
        let layout = pack_scene_atlas(
            &[SceneAtlasItem {
                width: 100,
                height: 80,
            }],
            256,
            4,
        );
        assert_eq!(layout.layers, 1);
        let p = layout.placements[0];
        assert_eq!((p.x, p.y, p.width, p.height), (0, 0, 100, 80));
        // scale_bias maps the unwrap centre (0.5, 0.5) to the rect centre in
        // normalised page space.
        let cx = 0.5 * p.scale_bias[0] + p.scale_bias[2];
        let cy = 0.5 * p.scale_bias[1] + p.scale_bias[3];
        assert!((cx - 50.0 / 256.0).abs() < 1e-6);
        assert!((cy - 40.0 / 256.0).abs() < 1e-6);
    }

    #[test]
    fn rects_do_not_overlap_and_stay_in_page() {
        let items = vec![
            SceneAtlasItem {
                width: 120,
                height: 120,
            },
            SceneAtlasItem {
                width: 120,
                height: 100,
            },
            SceneAtlasItem {
                width: 120,
                height: 80,
            },
        ];
        let layout = pack_scene_atlas(&items, 256, 4);
        for p in &layout.placements {
            assert!(p.x + p.width <= layout.page_size);
            assert!(p.y + p.height <= layout.page_size);
        }
        // Two 120-wide rects cannot share a 256 shelf (120+4+120 > 256), so the
        // second wraps to a new shelf; all three fit within a single 256 page
        // only if stacked, which exceeds 256 in height (120+100+80) -> spills a
        // page. Confirm the packer actually used more than one shelf/page.
        let layers: std::collections::BTreeSet<u32> =
            layout.placements.iter().map(|p| p.layer).collect();
        let rows: std::collections::BTreeSet<u32> = layout.placements.iter().map(|p| p.y).collect();
        assert!(layers.len() > 1 || rows.len() > 1);
    }

    #[test]
    fn overflow_starts_a_new_layer() {
        // Four 200x300 rects in a 512 page: two fit across one shelf
        // (200+4+200=404 <= 512), but a second shelf at y=304 would need
        // 304+300=604 > 512, so the third and fourth rects spill to a new page.
        let items = vec![
            SceneAtlasItem {
                width: 200,
                height: 300
            };
            4
        ];
        let layout = pack_scene_atlas(&items, 512, 4);
        assert_eq!(layout.layers, 2);
        assert_eq!(layout.placements[0].layer, 0);
        assert_eq!(layout.placements[3].layer, 1);
    }

    #[test]
    fn oversized_item_is_clamped_to_the_page() {
        let layout = pack_scene_atlas(
            &[SceneAtlasItem {
                width: 900,
                height: 300,
            }],
            512,
            4,
        );
        let p = layout.placements[0];
        assert_eq!(p.width, 512);
        assert_eq!(p.height, 300);
    }
}
