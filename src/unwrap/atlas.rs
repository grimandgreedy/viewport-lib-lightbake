//! Placing flattened charts on atlas pages.

use super::UnwrapOptions;

/// Where one chart lands.
#[derive(Clone, Copy, Debug)]
pub(super) struct Placed {
    pub page: u32,
    /// Texel position of the chart's origin after turning.
    pub origin: [f32; 2],
    /// Texels per world unit for this chart.
    pub scale: f32,
    /// Turned a quarter turn counter-clockwise.
    pub turned: bool,
}

impl Placed {
    /// Texel position of a chart point `uv` (world units, in a chart whose
    /// bounding box is `extent`).
    pub fn texel(&self, uv: [f32; 2], extent: [f32; 2]) -> [f32; 2] {
        let p = if self.turned {
            [extent[1] - uv[1], uv[0]]
        } else {
            uv
        };
        [
            self.origin[0] + p[0] * self.scale,
            self.origin[1] + p[1] * self.scale,
        ]
    }
}

pub(super) struct Atlas {
    pub width: u32,
    pub height: u32,
    pub pages: u32,
    pub placed: Vec<Placed>,
}

/// Pack charts of the given world-unit `extents` (total surface `area`) by
/// `opts`. Shelf packing on bounding rectangles.
pub(super) fn pack(extents: &[[f32; 2]], area: f32, opts: &UnwrapOptions) -> Atlas {
    let margin = opts.padding + opts.bilinear as u32;
    if opts.texels_per_unit > 0.0 {
        let limit = (opts.resolution > 0).then_some(opts.resolution);
        return shelf(
            extents,
            opts.texels_per_unit,
            limit,
            margin,
            opts.max_chart_size,
        );
    }
    // Find a density that fits one page of the requested size.
    let res = if opts.resolution > 0 {
        opts.resolution
    } else {
        1024
    };
    let mut tpu = (0.75 * (res as f32).powi(2) / area.max(1e-30)).sqrt();
    let mut atlas = shelf(extents, tpu, Some(res), margin, opts.max_chart_size);
    for _ in 0..48 {
        if atlas.pages <= 1 {
            break;
        }
        tpu *= 0.9;
        atlas = shelf(extents, tpu, Some(res), margin, opts.max_chart_size);
    }
    atlas
}

fn shelf(extents: &[[f32; 2]], tpu: f32, limit: Option<u32>, margin: u32, max_chart: u32) -> Atlas {
    // Chart scale and rectangle (landscape) per chart.
    let mut rects = Vec::with_capacity(extents.len());
    for e in extents {
        let longest = e[0].max(e[1]) * tpu;
        let mut scale = tpu;
        if let Some(l) = limit {
            let room = l.saturating_sub(2 * margin + 1).max(1) as f32;
            if longest > room {
                scale *= room / longest;
            }
        }
        if max_chart > 0 && longest * scale / tpu > max_chart as f32 {
            scale *= max_chart as f32 / (longest * scale / tpu);
        }
        let turned = e[1] > e[0];
        let (w, h) = if turned { (e[1], e[0]) } else { (e[0], e[1]) };
        let w = (w * scale).ceil().max(1.0) as u32 + 2 * margin;
        let h = (h * scale).ceil().max(1.0) as u32 + 2 * margin;
        rects.push((w, h, scale, turned));
    }
    let mut order: Vec<usize> = (0..rects.len()).collect();
    order.sort_by(|&a, &b| {
        rects[b]
            .1
            .cmp(&rects[a].1)
            .then(rects[b].0.cmp(&rects[a].0))
            .then(a.cmp(&b))
    });
    let shelf_width = match limit {
        Some(l) => l,
        None => {
            let sum: f64 = rects.iter().map(|r| r.0 as f64 * r.1 as f64).sum();
            let widest = rects.iter().map(|r| r.0).max().unwrap_or(1);
            (sum.sqrt().ceil() as u32).max(widest)
        }
    };
    let mut placed = vec![
        Placed {
            page: 0,
            origin: [0.0; 2],
            scale: tpu,
            turned: false
        };
        rects.len()
    ];
    let (mut x, mut y, mut row, mut page) = (0u32, 0u32, 0u32, 0u32);
    let (mut width, mut height) = (1u32, 1u32);
    for &i in &order {
        let (w, h, scale, turned) = rects[i];
        if x > 0 && x + w > shelf_width {
            y += row;
            x = 0;
            row = 0;
        }
        if let Some(l) = limit {
            if y > 0 && y + h > l {
                page += 1;
                x = 0;
                y = 0;
                row = 0;
            }
        }
        placed[i] = Placed {
            page,
            origin: [(x + margin) as f32, (y + margin) as f32],
            scale,
            turned,
        };
        x += w;
        row = row.max(h);
        width = width.max(x);
        height = height.max(y + h);
    }
    if let Some(l) = limit {
        width = width.min(l);
        height = height.min(l);
    }
    Atlas {
        width,
        height,
        pages: page + 1,
        placed,
    }
}
