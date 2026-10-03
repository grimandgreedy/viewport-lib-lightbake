//! Placing flattened charts on atlas pages.
//!
//! Each chart is rasterised into a bit image at the atlas density, covering
//! every texel the chart touches, then grown by the gutter on all sides. Charts
//! are placed largest first, each at the lowest (then leftmost) position where
//! its image overlaps nothing already placed, upright or turned a quarter turn,
//! whichever reaches less far. Two charts' images never overlap, so their
//! texels end up at least twice the gutter apart.

use super::UnwrapOptions;
use super::param::Chart;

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

/// Ranking of a candidate position: the used extent's longer side, its area,
/// row, column.
type Key = (u64, u64, u32, u32);

trait KeyMax {
    const MAX: Self;
}

impl KeyMax for Key {
    const MAX: Key = (u64::MAX, u64::MAX, u32::MAX, u32::MAX);
}

/// Empty texels kept around each chart's image, and whether the image covers
/// what bilinear filtering reads rather than only what the chart covers.
#[derive(Clone, Copy, Debug)]
struct Gutter {
    padding: u32,
    bilinear: bool,
}

/// Fraction of a page the first density guess aims to cover.
const FIRST_GUESS_FILL: f32 = 0.6;

/// Pack `charts` (total surface `area`) by `opts`.
pub(super) fn pack(charts: &[Chart], area: f32, opts: &UnwrapOptions) -> Atlas {
    let gutter = Gutter {
        padding: opts.padding,
        bilinear: opts.bilinear,
    };
    let max_chart = opts.max_chart_size;
    if opts.texels_per_unit > 0.0 {
        let limit = (opts.resolution > 0).then_some(opts.resolution);
        return pack_at(charts, opts.texels_per_unit, limit, gutter, max_chart);
    }
    // No density given: find the densest that still fits one page.
    let res = if opts.resolution > 0 {
        opts.resolution
    } else {
        1024
    };
    let at = |tpu: f32| pack_at(charts, tpu, Some(res), gutter, max_chart);
    let mut tpu = (FIRST_GUESS_FILL * (res as f32).powi(2) / area.max(1e-30)).sqrt();
    let mut atlas = at(tpu);
    let (mut good, mut bad);
    if atlas.pages == 1 {
        good = tpu;
        bad = f32::INFINITY;
        for _ in 0..8 {
            let next = at(tpu * 1.25);
            if next.pages > 1 {
                bad = tpu * 1.25;
                break;
            }
            tpu *= 1.25;
            good = tpu;
            atlas = next;
        }
    } else {
        bad = tpu;
        good = 0.0;
        for _ in 0..40 {
            tpu *= 0.8;
            let next = at(tpu);
            if next.pages == 1 {
                good = tpu;
                atlas = next;
                break;
            }
            bad = tpu;
        }
    }
    if good > 0.0 && bad.is_finite() {
        for _ in 0..4 {
            let mid = 0.5 * (good + bad);
            let next = at(mid);
            if next.pages == 1 {
                good = mid;
                atlas = next;
            } else {
                bad = mid;
            }
        }
    }
    atlas
}

/// Pack at `tpu` texels per unit. With a `limit`, pages are at most that size
/// and charts spill onto more pages; without one, everything goes on one page
/// whose width is chosen so the result is roughly square.
fn pack_at(
    charts: &[Chart],
    tpu: f32,
    limit: Option<u32>,
    gutter: Gutter,
    max_chart: u32,
) -> Atlas {
    let images: Vec<[Image; 2]> = crate::par::map(charts, |_, c| {
        let scale = chart_scale(c.extent, tpu, limit, gutter, max_chart);
        [
            Image::of(c, scale, false, gutter),
            Image::of(c, scale, true, gutter),
        ]
    });
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| {
        let key = |i: usize| {
            let im = &images[i][0];
            (im.w + im.h, im.w * im.h)
        };
        key(b).cmp(&key(a)).then(a.cmp(&b))
    });
    match limit {
        Some(l) => place(&images, &order, l, Some(l)),
        None => {
            // No page limit: try a range of page widths around the square one
            // and keep whichever packs into the smallest area without one side
            // reaching twice the other (or the squarest, if none manages).
            let area: f64 = images.iter().map(|i| i[0].w as f64 * i[0].h as f64).sum();
            let widest = images.iter().map(|i| i[0].w.min(i[1].w)).max().unwrap_or(1);
            let square = area.sqrt();
            let size = |a: &Atlas| a.width as u64 * a.height as u64;
            let aspect = |a: &Atlas| a.width.max(a.height) as f32 / a.width.min(a.height) as f32;
            let mut best: Option<Atlas> = None;
            let mut squarest: Option<Atlas> = None;
            for f in [0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6] {
                let width = ((square * f).ceil() as u32).max(widest).max(1);
                let atlas = place(&images, &order, width, None);
                if aspect(&atlas) <= 2.0 && best.as_ref().is_none_or(|b| size(&atlas) < size(b)) {
                    best = Some(atlas);
                } else if best.is_none()
                    && squarest.as_ref().is_none_or(|b| aspect(&atlas) < aspect(b))
                {
                    squarest = Some(atlas);
                }
            }
            best.or(squarest).unwrap()
        }
    }
}

/// Texels per unit for one chart: `tpu`, reduced if the chart would not fit a
/// page or would exceed `max_chart` texels.
fn chart_scale(
    extent: [f32; 2],
    tpu: f32,
    limit: Option<u32>,
    gutter: Gutter,
    max_chart: u32,
) -> f32 {
    let longest = extent[0].max(extent[1]);
    if longest <= 0.0 {
        return tpu;
    }
    let mut scale = tpu;
    if let Some(l) = limit {
        let edge = gutter.padding + gutter.bilinear as u32;
        let room = l.saturating_sub(2 * edge + 1).max(1) as f32;
        if longest * scale > room {
            scale = room / longest * (1.0 - 1e-6);
        }
    }
    if max_chart > 0 && longest * scale > max_chart as f32 {
        scale = max_chart as f32 / longest * (1.0 - 1e-6);
    }
    scale
}

fn place(images: &[[Image; 2]], order: &[usize], width: u32, height: Option<u32>) -> Atlas {
    let mut pages: Vec<Page> = Vec::new();
    let mut placed = vec![
        Placed {
            page: 0,
            origin: [0.0; 2],
            scale: 0.0,
            turned: false
        };
        images.len()
    ];
    let (mut lo, mut hi) = ([u32::MAX; 2], [0u32; 2]);
    for &i in order {
        let mut best: Option<(u32, u32, u32, usize)> = None;
        let mut best_key = Key::MAX;
        for (p, page) in pages.iter().enumerate() {
            for turn in 0..2 {
                let im = &images[i][turn];
                if let Some((x, y, key)) = page.find(im) {
                    if key < best_key {
                        best_key = key;
                        best = Some((p as u32, x, y, turn));
                    }
                }
            }
            if best.is_some() {
                break;
            }
        }
        let (p, x, y, turn) = match best {
            Some(b) => b,
            None => {
                pages.push(Page::new(width, height));
                let p = pages.len() - 1;
                let turn = if images[i][0].fits(width, height) {
                    0
                } else {
                    1
                };
                let (x, y, _) = pages[p]
                    .find(&images[i][turn])
                    .expect("an empty page holds any chart scaled to fit it");
                (p as u32, x, y, turn)
            }
        };
        let im = &images[i][turn];
        pages[p as usize].set(im, x, y);
        let pad = im.padding;
        lo = [lo[0].min(x + pad), lo[1].min(y + pad)];
        hi = [hi[0].max(x + im.w - pad), hi[1].max(y + im.h - pad)];
        placed[i] = Placed {
            page: p,
            origin: [x as f32 + im.inset, y as f32 + im.inset],
            scale: im.scale,
            turned: turn == 1,
        };
    }
    // Crop to what the charts themselves cover: the gutter is only needed
    // between charts, not around the outside.
    if lo[0] > hi[0] {
        lo = [0, 0];
        hi = [1, 1];
    }
    for p in &mut placed {
        p.origin = [p.origin[0] - lo[0] as f32, p.origin[1] - lo[1] as f32];
    }
    let width = (hi[0] - lo[0]).max(1);
    let height = (hi[1] - lo[1]).max(1);
    Atlas {
        width,
        height,
        pages: pages.len().max(1) as u32,
        placed,
    }
}

/// A chart rasterised at a given scale and turn, grown by the gutter. Bits are
/// rows of 64-texel words, bit `k` of word `j` being texel `64 j + k`.
struct Image {
    w: u32,
    h: u32,
    words: usize,
    bits: Vec<u64>,
    /// First and last set texel per row; `left` is `u32::MAX` for an empty row.
    left: Vec<u32>,
    right: Vec<u32>,
    scale: f32,
    /// Texels from the image's corner to the chart's origin.
    inset: f32,
    padding: u32,
}

impl Image {
    fn of(chart: &Chart, scale: f32, turned: bool, gutter: Gutter) -> Image {
        let e = chart.extent;
        let (ew, eh) = if turned { (e[1], e[0]) } else { (e[0], e[1]) };
        // A texel belongs to the chart when the square of half-width `reach`
        // around its centre overlaps the chart: half a texel for the texels the
        // chart covers, a whole texel for every texel bilinear filtering of the
        // chart reads. For bilinear the chart starts on a texel centre, so
        // nothing left of or below it is read.
        let (reach, shift) = if gutter.bilinear {
            (1.0f32, 0.5f32)
        } else {
            (0.5, 0.0)
        };
        let cells = |len: f32| (shift + len * scale + reach - 0.5).ceil().max(1.0) as usize;
        let (rw, rh) = (cells(ew), cells(eh));
        let m = gutter.padding as usize;
        let (w, h) = (rw + 2 * m, rh + 2 * m);
        let words = w.div_ceil(64);
        // Raw coverage, in rows of image width so it can be shifted in place.
        let mut raw = vec![0u64; words * rh];
        let to_texel = |p: [f32; 2]| {
            let q = if turned { [e[1] - p[1], p[0]] } else { p };
            [q[0] * scale + shift, q[1] * scale + shift]
        };
        // First and last texel whose reach overlaps `lo..hi` (strictly).
        let range = |lo: f32, hi: f32, n: usize| {
            let first = ((lo - 0.5 - reach).floor() + 1.0).max(0.0) as usize;
            let last = (hi + reach - 0.5).ceil() - 1.0;
            if last < 0.0 {
                return None;
            }
            let last = (last as usize).min(n - 1);
            (first <= last).then_some((first, last))
        };
        for tri in chart.corners.chunks_exact(3) {
            let t = [
                to_texel(chart.uv[tri[0] as usize]),
                to_texel(chart.uv[tri[1] as usize]),
                to_texel(chart.uv[tri[2] as usize]),
            ];
            let lo = t.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            let hi = t.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
            let Some((y0, y1)) = range(lo, hi, rh) else {
                continue;
            };
            for y in y0..=y1 {
                let centre = y as f32 + 0.5;
                let Some((a, b)) = span(&t, centre - reach, centre + reach) else {
                    continue;
                };
                if let Some((x0, x1)) = range(a, b, rw) {
                    fill_bits(&mut raw[y * words..(y + 1) * words], x0, x1);
                }
            }
        }
        // Grow by the padding: raw texel x sits at x + m and covers the square
        // of m around it, so image texels x..=x + 2m in rows y..=y + 2m.
        let mut wide = vec![0u64; words * rh];
        for y in 0..rh {
            let src = &raw[y * words..(y + 1) * words];
            let dst = &mut wide[y * words..(y + 1) * words];
            for d in 0..=2 * m {
                or_shifted(dst, src, d);
            }
        }
        let mut bits = vec![0u64; words * h];
        for y in 0..rh {
            for r in y..=y + 2 * m {
                for k in 0..words {
                    bits[r * words + k] |= wide[y * words + k];
                }
            }
        }
        let mut left = vec![u32::MAX; h];
        let mut right = vec![0; h];
        for r in 0..h {
            let row = &bits[r * words..(r + 1) * words];
            if let Some(k) = row.iter().position(|&b| b != 0) {
                left[r] = (k * 64) as u32 + row[k].trailing_zeros();
            }
            if let Some(k) = row.iter().rposition(|&b| b != 0) {
                right[r] = (k * 64) as u32 + 63 - row[k].leading_zeros();
            }
        }
        Image {
            w: w as u32,
            h: h as u32,
            words,
            bits,
            left,
            right,
            scale,
            inset: gutter.padding as f32 + shift,
            padding: gutter.padding,
        }
    }

    fn fits(&self, width: u32, height: Option<u32>) -> bool {
        self.w <= width && height.is_none_or(|h| self.h <= h)
    }

    /// Bits of row `r` shifted left by `shift` (< 64): word `k` of the result.
    fn shifted(&self, r: usize, k: usize, shift: u32) -> u64 {
        let row = &self.bits[r * self.words..(r + 1) * self.words];
        let lo = if k < row.len() { row[k] << shift } else { 0 };
        let hi = if shift > 0 && k > 0 && k - 1 < row.len() {
            row[k - 1] >> (64 - shift)
        } else {
            0
        };
        lo | hi
    }
}

/// The x range of the part of a triangle inside the band `y0..=y1`, or `None`
/// if it misses the band.
fn span(t: &[[f32; 2]; 3], y0: f32, y1: f32) -> Option<(f32, f32)> {
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    let mut take = |x: f32| {
        lo = lo.min(x);
        hi = hi.max(x);
    };
    for k in 0..3 {
        let (a, b) = (t[k], t[(k + 1) % 3]);
        if a[1] >= y0 && a[1] <= y1 {
            take(a[0]);
        }
        for line in [y0, y1] {
            if (a[1] - line) * (b[1] - line) < 0.0 {
                take(a[0] + (b[0] - a[0]) * (line - a[1]) / (b[1] - a[1]));
            }
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// Highest set bit of a row of words in `lo..=hi`.
fn highest_set(row: &[u64], lo: u32, hi: u32) -> Option<u32> {
    let (lo, hi) = (lo as usize, hi as usize);
    for k in (lo / 64..=hi / 64).rev() {
        let from = if k == lo / 64 { lo % 64 } else { 0 };
        let to = if k == hi / 64 { hi % 64 } else { 63 };
        let v = row[k] & (u64::MAX >> (63 - to)) & (u64::MAX << from);
        if v != 0 {
            return Some((k * 64 + 63 - v.leading_zeros() as usize) as u32);
        }
    }
    None
}

/// Set bits `x0..=x1` of a row of words.
fn fill_bits(row: &mut [u64], x0: usize, x1: usize) {
    for k in x0 / 64..=x1 / 64 {
        let from = if k == x0 / 64 { x0 % 64 } else { 0 };
        let to = if k == x1 / 64 { x1 % 64 } else { 63 };
        let mask = (u64::MAX >> (63 - to)) & (u64::MAX << from);
        row[k] |= mask;
    }
}

/// `dst |= src << d`, across a row of words.
fn or_shifted(dst: &mut [u64], src: &[u64], d: usize) {
    let (words, bits) = (d / 64, (d % 64) as u32);
    for k in (words..dst.len()).rev() {
        let s = k - words;
        let mut v = src[s] << bits;
        if bits > 0 && s > 0 {
            v |= src[s - 1] >> (64 - bits);
        }
        dst[k] |= v;
    }
}

/// One atlas page's occupancy.
struct Page {
    width: u32,
    /// Fixed height, or `None` to grow downwards as needed.
    height: Option<u32>,
    words: usize,
    rows: Vec<u64>,
    used_w: u32,
    used_h: u32,
}

impl Page {
    fn new(width: u32, height: Option<u32>) -> Page {
        let words = (width as usize).div_ceil(64);
        Page {
            width,
            height,
            words,
            rows: vec![0; words * height.unwrap_or(0) as usize],
            used_w: 0,
            used_h: 0,
        }
    }

    fn row_count(&self) -> usize {
        self.rows.len() / self.words.max(1)
    }

    /// The free position for `im` that keeps the page's used extent smallest
    /// (longer side, then area, then lowest, then leftmost), among the leftmost
    /// free position of each row. Rows are tried a few texels apart, then the
    /// rows around the best refined.
    fn find(&self, im: &Image) -> Option<(u32, u32, Key)> {
        if im.w > self.width {
            return None;
        }
        let max_y = match self.height {
            Some(h) => h.checked_sub(im.h)?,
            None => self.used_h,
        };
        let key = |x: u32, y: u32| {
            let (w, h) = (self.used_w.max(x + im.w), self.used_h.max(y + im.h));
            (w.max(h) as u64, w as u64 * h as u64, y, x)
        };
        let step = (im.h / 8).clamp(1, 16);
        let mut best: Option<(u32, u32, Key)> = None;
        let try_row = |y: u32, best: &mut Option<(u32, u32, Key)>| {
            if let Some(x) = self.find_in_row(im, y) {
                let k = key(x, y);
                if best.is_none_or(|b| k < b.2) {
                    *best = Some((x, y, k));
                }
            }
        };
        let mut y = 0;
        loop {
            // Lower rows only add height: stop once the height alone passes
            // the best longer side so far.
            if best.is_some_and(|b| self.used_h.max(y + im.h) as u64 > b.2.0) {
                break;
            }
            try_row(y, &mut best);
            if y == max_y {
                break;
            }
            y = (y + step).min(max_y);
        }
        let (_, by, _) = best?;
        for fine in by.saturating_sub(step - 1)..(by + step).min(max_y + 1) {
            try_row(fine, &mut best);
        }
        best
    }

    fn find_in_row(&self, im: &Image, y: u32) -> Option<u32> {
        let mut x = 0;
        while x + im.w <= self.width {
            match self.collides(im, x, y) {
                None => return Some(x),
                Some(skip) => x += skip.max(1),
            }
        }
        None
    }

    /// `None` if `im` fits at `(x, y)`, else how far right to move before
    /// trying again. Each image row is treated as one solid span from its
    /// first to its last texel, so the image must move past the last occupied
    /// texel inside a blocked row's span; the exact test only runs once no
    /// span is blocked.
    fn collides(&self, im: &Image, x: u32, y: u32) -> Option<u32> {
        let rows = self.row_count();
        for r in 0..im.h as usize {
            let (l, rt) = (im.left[r], im.right[r]);
            let ay = y as usize + r;
            if l == u32::MAX || ay >= rows {
                continue;
            }
            let row = &self.rows[ay * self.words..(ay + 1) * self.words];
            if let Some(q) = highest_set(row, x + l, x + rt) {
                return Some(q + 1 - (x + l));
            }
        }
        let (base, shift) = ((x / 64) as usize, x % 64);
        for r in 0..im.h as usize {
            let ay = y as usize + r;
            if ay >= rows {
                break;
            }
            let row = &self.rows[ay * self.words..(ay + 1) * self.words];
            for k in 0..=im.words {
                let a = base + k;
                if a >= row.len() {
                    break;
                }
                if row[a] & im.shifted(r, k, shift) != 0 {
                    return Some(1);
                }
            }
        }
        None
    }

    fn set(&mut self, im: &Image, x: u32, y: u32) {
        let need = (y + im.h) as usize * self.words;
        if self.rows.len() < need {
            self.rows.resize(need, 0);
        }
        let (base, shift) = ((x / 64) as usize, x % 64);
        for r in 0..im.h as usize {
            let ay = y as usize + r;
            for k in 0..=im.words {
                let a = base + k;
                if a >= self.words {
                    break;
                }
                self.rows[ay * self.words + a] |= im.shifted(r, k, shift);
            }
        }
        self.used_w = self.used_w.max(x + im.w);
        self.used_h = self.used_h.max(y + im.h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(w: f32, h: f32) -> Chart {
        Chart {
            faces: vec![0, 1],
            verts: vec![0, 1, 2, 3],
            corners: vec![0, 1, 2, 0, 2, 3],
            uv: vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]],
            extent: [w, h],
        }
    }

    #[test]
    fn placed_images_stay_on_their_page_and_never_overlap() {
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let charts: Vec<Chart> = (0..60)
            .map(|_| rect(0.2 + next() * 2.0, 0.2 + next() * 0.8))
            .collect();
        let (tpu, limit) = (40.0, 128);
        let gutter = Gutter {
            padding: 2,
            bilinear: true,
        };
        let atlas = pack_at(&charts, tpu, Some(limit), gutter, 0);
        assert!(atlas.pages > 1, "the set is sized to spill");
        assert!(atlas.width <= limit && atlas.height <= limit);
        // Placements are cropped to the charts, so the padding around the
        // outside may sit off the page.
        let room = limit + 2 * gutter.padding;
        let mut pages: Vec<Page> = (0..atlas.pages)
            .map(|_| Page::new(room, Some(room)))
            .collect();
        for (c, p) in charts.iter().zip(&atlas.placed) {
            let im = Image::of(c, p.scale, p.turned, gutter);
            let x = (p.origin[0] - im.inset + gutter.padding as f32).round() as u32;
            let y = (p.origin[1] - im.inset + gutter.padding as f32).round() as u32;
            assert!(x + im.w <= room && y + im.h <= room);
            let page = &mut pages[p.page as usize];
            assert!(page.collides(&im, x, y).is_none(), "images overlap");
            page.set(&im, x, y);
            // Every corner lands inside the chart's own raw raster.
            for &uv in &c.uv {
                let t = p.texel(uv, c.extent);
                assert!(t[0] >= p.origin[0] - 1e-3 && t[1] >= p.origin[1] - 1e-3);
            }
        }
    }

    #[test]
    fn unbounded_packing_stays_within_two_to_one() {
        let charts: Vec<Chart> = (0..40).map(|k| rect(1.0 + (k % 5) as f32, 0.5)).collect();
        let gutter = Gutter {
            padding: 1,
            bilinear: false,
        };
        let atlas = pack_at(&charts, 20.0, None, gutter, 0);
        assert_eq!(atlas.pages, 1);
        let ratio = atlas.width.max(atlas.height) as f32 / atlas.width.min(atlas.height) as f32;
        assert!(ratio <= 2.0, "{} x {}", atlas.width, atlas.height);
    }
}
