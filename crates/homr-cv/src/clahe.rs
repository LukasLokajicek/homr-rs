//! createCLAHE(clipLimit, tileGridSize).apply for 8-bit images (modules/imgproc/src/clahe.cpp).
use crate::blur::reflect_101;
use crate::{on_its_own, Image};

pub fn clahe(image: &Image, clip_limit: f64, tiles_x: usize, tiles_y: usize) -> Image {
    assert_eq!(image.channels, 1);
    let (w, h) = (image.width, image.height);
    // An image the grid does not divide is extended on the right and at the bottom, by a whole step on a side that
    // the grid does divide.
    let (pw, ph) = if w % tiles_x == 0 && h % tiles_y == 0 {
        (w, h)
    } else {
        (w + tiles_x - w % tiles_x, h + tiles_y - h % tiles_y)
    };
    let (tw, th) = (pw / tiles_x, ph / tiles_y);
    let area = tw * th;
    let scale = 255.0f32 / area as f32;
    let limit = if clip_limit > 0.0 { ((clip_limit * area as f64 / 256.0) as i32).max(1) } else { 0 };

    let mut luts = vec![[0u8; 256]; tiles_x * tiles_y];
    let mut hists = vec![[0i32; 256]; tiles_x];
    for ty in 0..tiles_y {
        for hist in hists.iter_mut() {
            hist.fill(0);
        }
        for y in ty * th..(ty + 1) * th {
            let row = image.row(reflect_101(y as isize, h));
            on_its_own(|| {
                for (tx, hist) in hists.iter_mut().enumerate() {
                    let (from, to) = (tx * tw, (tx + 1) * tw);
                    for &v in &row[from.min(w)..to.min(w)] {
                        hist[v as usize] += 1;
                    }
                    for x in from.max(w)..to.max(w) {
                        hist[row[reflect_101(x as isize, w)] as usize] += 1;
                    }
                }
            });
        }
        for (tx, hist) in hists.iter_mut().enumerate() {
            clip(hist, limit);
            let lut = &mut luts[ty * tiles_x + tx];
            let mut sum = 0;
            for (l, &n) in lut.iter_mut().zip(hist.iter()) {
                sum += n;
                *l = round_u8(sum as f32 * scale);
            }
        }
    }

    // For each column: the tiles on both sides, and the weight of the right one.
    let columns: Vec<(usize, usize, f32)> = axis(w, tw, tiles_x);
    let rows = axis(h, th, tiles_y);
    let mut out = Image::filled(w, h, 1, 0);
    for (y, &(ty1, ty2, ya)) in rows.iter().enumerate() {
        let upper = &luts[ty1 * tiles_x..(ty1 + 1) * tiles_x];
        let lower = &luts[ty2 * tiles_x..(ty2 + 1) * tiles_x];
        let ya1 = 1.0 - ya;
        on_its_own(|| {
            for ((o, &v), &(tx1, tx2, xa)) in out.row_mut(y).iter_mut().zip(image.row(y)).zip(&columns) {
                let v = v as usize;
                let xa1 = 1.0 - xa;
                let top = upper[tx1][v] as f32 * xa1 + upper[tx2][v] as f32 * xa;
                let bottom = lower[tx1][v] as f32 * xa1 + lower[tx2][v] as f32 * xa;
                *o = round_u8(top * ya1 + bottom * ya);
            }
        });
    }
    out
}

fn axis(size: usize, tile: usize, tiles: usize) -> Vec<(usize, usize, f32)> {
    let inverse = 1.0f32 / tile as f32;
    (0..size)
        .map(|i| {
            let at = i as f32 * inverse - 0.5;
            let first = at.floor();
            let index = first as i32;
            (index.max(0) as usize, ((index + 1) as usize).min(tiles - 1), at - first)
        })
        .collect()
}

/// Cuts the histogram at the limit and spreads what was cut over all values.
fn clip(hist: &mut [i32; 256], limit: i32) {
    if limit <= 0 {
        return;
    }
    let mut clipped = 0;
    for n in hist.iter_mut() {
        if *n > limit {
            clipped += *n - limit;
            *n = limit;
        }
    }
    let (batch, mut residual) = (clipped / 256, clipped % 256);
    for n in hist.iter_mut() {
        *n += batch;
    }
    if residual != 0 {
        let step = (256 / residual).max(1) as usize;
        let mut i = 0;
        while i < 256 && residual > 0 {
            hist[i] += 1;
            i += step;
            residual -= 1;
        }
    }
}

/// saturate_cast<uchar> of a value that is not negative: halves go to the even neighbour. Adding 2^23 leaves the
/// rounded value in the lowest bits.
pub(crate) fn round_u8(value: f32) -> u8 {
    // Not `min`, which is a slow call in WASM.
    let value = if value < 255.0 { value } else { 255.0 };
    (value + 8_388_608.0).to_bits() as u8
}
