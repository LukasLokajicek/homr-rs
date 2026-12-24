//! Pillow's Image.resize with the bicubic filter (src/libImaging/Resample.c), for 8-bit images.
use crate::simd::{load, I32x4};
use crate::{on_its_own, Image};

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// For each output position: the first input used, and the fixed-point weights from there.
struct Weights {
    size: usize,
    first: Vec<usize>,
    count: Vec<usize>,
    /// `size` for each output: zeros after those that count.
    weights: Vec<i32>,
}

impl Weights {
    fn new(input: usize, output: usize) -> Self {
        let scale = input as f64 / output as f64;
        let filter_scale = scale.max(1.0);
        let support = 2.0 * filter_scale;
        // Filled up to blocks of four, which are computed at once.
        let size = (support.ceil() as usize * 2 + 1).next_multiple_of(4);
        let inverse = 1.0 / filter_scale;
        let mut r = Weights { size, first: vec![], count: vec![], weights: vec![0; output * size] };
        let mut k = vec![0f64; size];
        for i in 0..output {
            let center = (i as f64 + 0.5) * scale;
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let last = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let count = last - first;
            let mut sum = 0.0;
            for (x, w) in k[..count].iter_mut().enumerate() {
                *w = bicubic(((x + first) as f64 - center + 0.5) * inverse);
                sum += *w;
            }
            for (target, w) in r.weights[i * size..].iter_mut().zip(&k[..count]) {
                let w = if sum != 0.0 { w / sum } else { *w };
                let half = if w < 0.0 { -0.5 } else { 0.5 };
                *target = (half + w * (1u32 << PRECISION_BITS) as f64) as i32;
            }
            r.first.push(first);
            r.count.push(count);
        }
        r
    }

    fn of(&self, i: usize) -> (usize, &[i32]) {
        (self.first[i], &self.weights[i * self.size..i * self.size + self.count[i]])
    }
}

fn clip8(value: i32) -> u8 {
    (value >> PRECISION_BITS).clamp(0, 255) as u8
}

const HALF: i32 = 1 << (PRECISION_BITS - 1);

/// Resizes rows from..from + count to a new width.
fn horizontal(image: &Image, width: usize, from: usize, count: usize, weights: &Weights) -> Image {
    let mut out = Image::filled(width, count, image.channels, 0);
    // A row with room after its last pixel, so that four values can be read from any pixel on.
    let mut source = vec![0u8; image.stride() + 3];
    for y in 0..count {
        source[..image.stride()].copy_from_slice(image.row(y + from));
        on_its_own(|| match image.channels {
            1 => {
                for (x, target) in out.row_mut(y).iter_mut().enumerate() {
                    let w = &weights.weights[x * weights.size..][..weights.count[x].next_multiple_of(4)];
                    let mut sums = I32x4::all(0);
                    for (i, k) in w.chunks_exact(4).enumerate() {
                        let values = I32x4::from_bytes(load(&source, weights.first[x] + 4 * i));
                        sums = sums + values * I32x4::new(load(k, 0));
                    }
                    *target = clip8(HALF + sums.values().iter().sum::<i32>());
                }
            }
            3 => {
                for (x, target) in out.row_mut(y).chunks_exact_mut(3).enumerate() {
                    let (first, w) = weights.of(x);
                    let mut sums = I32x4::all(HALF);
                    for (i, &k) in w.iter().enumerate() {
                        sums = sums + I32x4::from_bytes(load(&source, (first + i) * 3)) * I32x4::all(k);
                    }
                    for (t, sum) in target.iter_mut().zip(sums.values()) {
                        *t = clip8(sum);
                    }
                }
            }
            n => panic!("{n} channels"),
        });
    }
    out
}

/// Resizes to a new height; the image starts at row `shift` of the one the weights are for.
fn vertical(image: &Image, height: usize, shift: usize, weights: &Weights) -> Image {
    /// Few enough values for the registers of a processor.
    const BLOCK: usize = 32;
    let mut out = Image::filled(image.width, height, image.channels, 0);
    for y in 0..height {
        let (first, w) = weights.of(y);
        let rows: Vec<(&[u8], i32)> = w.iter().enumerate().map(|(i, &k)| (image.row(first - shift + i), k)).collect();
        on_its_own(|| {
            let mut blocks = out.row_mut(y).chunks_exact_mut(BLOCK);
            let mut x = 0;
            for target in &mut blocks {
                let mut sums = [HALF; BLOCK];
                for &(row, k) in &rows {
                    let values: &[u8; BLOCK] = row[x..x + BLOCK].try_into().unwrap();
                    for i in 0..BLOCK {
                        sums[i] += values[i] as i32 * k;
                    }
                }
                for i in 0..BLOCK {
                    target[i] = clip8(sums[i]);
                }
                x += BLOCK;
            }
            for (i, o) in blocks.into_remainder().iter_mut().enumerate() {
                *o = clip8(rows.iter().fold(HALF, |sum, &(row, k)| sum + row[x + i] as i32 * k));
            }
        });
    }
    out
}

pub fn resample_bicubic(image: &Image, width: usize, height: usize) -> Image {
    let horiz = (width != image.width).then(|| Weights::new(image.width, width));
    let vert = (height != image.height).then(|| Weights::new(image.height, height));
    let (w0, h0) = (image.width as i64, image.height as i64);
    // Pillow runs the vertical pass first when the height shrinks more than twice as much as the width.
    let vertical_first = h0 - height as i64 > 0 && h0 - height as i64 > (w0 - width as i64) * 2;
    match (horiz, vert) {
        (None, None) => image.clone(),
        (Some(h), None) => horizontal(image, width, 0, image.height, &h),
        (None, Some(v)) => vertical(image, height, 0, &v),
        (Some(h), Some(v)) if vertical_first => {
            let temp = vertical(image, height, 0, &v);
            horizontal(&temp, width, 0, height, &h)
        }
        (Some(h), Some(v)) => {
            // Only the rows the vertical pass will read.
            let first = v.first[0];
            let last = v.first[height - 1] + v.count[height - 1];
            let temp = horizontal(image, width, first, last - first, &h);
            vertical(&temp, height, first, &v)
        }
    }
}
