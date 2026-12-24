//! resize with INTER_LINEAR and INTER_AREA (modules/imgproc/src/resize.cpp). Pillow's bicubic resize is in resample.rs.
use crate::clahe::round_u8;
use crate::simd::{load, F32x4};
use crate::{on_its_own, FloatImage, Image, Rect};

/// For each output position between two input positions: the first of them, and the weights of both. The position may
/// lie before the first input or after the last.
type Between = Vec<(isize, [f32; 2])>;

/// The scale from output to input, computed as OpenCV does.
fn scale(input: usize, output: usize) -> f64 {
    1.0 / (output as f64 / input as f64)
}

fn between(input: usize, output: usize) -> Between {
    let scale = scale(input, output);
    let positions = (0..output).map(|i| {
        let at = ((i as f64 + 0.5) * scale - 0.5) as f32;
        let first = at.floor();
        let share = at - first;
        (first as isize, [1.0 - share, share])
    });
    positions.collect()
}

/// The positions INTER_AREA takes when the image grows in some direction: most outputs repeat one input.
fn between_area(input: usize, output: usize) -> Between {
    let (inverse, scale) = (output as f64 / input as f64, scale(input, output));
    let positions = (0..output).map(|i| {
        let first = (i as f64 * scale).floor();
        let share = ((i + 1) as f64 - (first + 1.0) * inverse) as f32;
        let share = if share <= 0.0 { 0.0 } else { share - share.floor() };
        (first as isize, [1.0 - share, share])
    });
    positions.collect()
}

/// Along a row, positions beyond the ends take the value at the end.
fn keep_inside(mut columns: Between, input: usize) -> Between {
    for (first, weights) in &mut columns {
        if *first < 0 {
            (*first, *weights) = (0, [1.0, 0.0]);
        } else if *first as usize >= input - 1 {
            (*first, *weights) = (input as isize - 1, [1.0, 0.0]);
        }
    }
    columns
}

/// Interpolates between rows and columns. `horizontal` resizes a row, `vertical` mixes two resized rows.
fn interpolate<T: Copy + Default>(
    height: usize,
    stride: usize,
    rows: &Between,
    mut horizontal: impl FnMut(usize, &mut [T]),
    mut vertical: impl FnMut(usize, &[T], &[T], [f32; 2]),
) {
    // The two rows needed last, as neighbouring outputs often share them.
    let mut resized = [vec![T::default(); stride], vec![T::default(); stride]];
    let mut sources = [usize::MAX; 2];
    for (y, &(first, weights)) in rows.iter().enumerate() {
        let wanted = [first, first + 1].map(|r| r.clamp(0, height as isize - 1) as usize);
        if sources[1] == wanted[0] {
            resized.swap(0, 1);
            sources.swap(0, 1);
        }
        for k in 0..2 {
            if sources[k] != wanted[k] {
                horizontal(wanted[k], &mut resized[k]);
                sources[k] = wanted[k];
            }
        }
        vertical(y, &resized[0], &resized[1], weights);
    }
}

/// The input positions, in values rather than pixels, and the weights for each value of an output row.
fn per_value(columns: &Between, input: usize, channels: usize) -> Vec<(u32, u32, [f32; 2])> {
    let mut values = Vec::with_capacity(columns.len() * channels);
    for &(first, weights) in columns {
        let second = (first as usize + 1).min(input - 1);
        values.extend(
            (0..channels).map(|c| ((first as usize * channels + c) as u32, (second * channels + c) as u32, weights)),
        );
    }
    values
}

fn interpolate_u8(image: &Image, columns: Between, rows: Between) -> Image {
    let (width, height) = (columns.len(), rows.len());
    // Weights are fixed-point numbers with 11 bits.
    let fixed = |w: [f32; 2]| w.map(|w| (w * 2048.0).round_ties_even() as i32);
    let columns: Vec<_> = per_value(&keep_inside(columns, image.width), image.width, image.channels)
        .into_iter()
        .map(|(a, b, w)| (a, b, fixed(w)))
        .collect();
    let mut out = Image::filled(width, height, image.channels, 0);
    let horizontal = |y: usize, target: &mut [i32]| {
        let source = image.row(y);
        for (t, &(a, b, [wa, wb])) in target.iter_mut().zip(&columns) {
            *t = source[a as usize] as i32 * wa + source[b as usize] as i32 * wb;
        }
    };
    let vertical = |y: usize, upper: &[i32], lower: &[i32], weights: [f32; 2]| {
        let [wa, wb] = fixed(weights);
        for (o, (&a, &b)) in out.row_mut(y).iter_mut().zip(upper.iter().zip(lower)) {
            *o = ((((wa * (a >> 4)) >> 16) + ((wb * (b >> 4)) >> 16) + 2) >> 2) as u8;
        }
    };
    interpolate(image.height, width * image.channels, &rows, horizontal, vertical);
    out
}

fn interpolate_float(image: &FloatImage, width: usize, height: usize, columns: Between, rows: Between) -> FloatImage {
    let columns = per_value(&keep_inside(columns, image.width), image.width, image.channels);
    let mut out = FloatImage::filled(width, height, image.channels, 0.0);
    let horizontal = |y: usize, target: &mut [f32]| {
        let source = image.row(y);
        for (t, &(a, b, [wa, wb])) in target.iter_mut().zip(&columns) {
            *t = source[a as usize] * wa + source[b as usize] * wb;
        }
    };
    let vertical = |y: usize, upper: &[f32], lower: &[f32], [wa, wb]: [f32; 2]| {
        for (o, (&a, &b)) in out.row_mut(y).iter_mut().zip(upper.iter().zip(lower)) {
            *o = a * wa + b * wb;
        }
    };
    interpolate(image.height, width * image.channels, &rows, horizontal, vertical);
    out
}

/// How many inputs make one output, when that is a whole number in both directions.
fn whole_scales(input: (usize, usize), output: (usize, usize)) -> Option<(usize, usize)> {
    let whole = |input, output| {
        let scale = scale(input, output);
        let rounded = scale.round_ties_even();
        ((scale - rounded).abs() < f64::EPSILON).then_some(rounded as usize)
    };
    Some((whole(input.0, output.0)?, whole(input.1, output.1)?)).filter(|s| s.0 > 0 && s.1 > 0)
}

/// An input that is part of an output, and its share of it.
struct Part {
    from: usize,
    to: usize,
    share: f32,
}

fn parts(input: usize, output: usize) -> Vec<Part> {
    let scale = scale(input, output);
    let mut parts = Vec::with_capacity(input + output);
    for to in 0..output {
        let start = to as f64 * scale;
        let end = start + scale;
        let size = scale.min(input as f64 - start);
        let last = (end.floor() as usize).min(input - 1);
        let first = (start.ceil() as usize).min(last);
        if first as f64 - start > 1e-3 {
            parts.push(Part { from: first - 1, to, share: ((first as f64 - start) / size) as f32 });
        }
        parts.extend((first..last).map(|from| Part { from, to, share: (1.0 / size) as f32 }));
        if end - last as f64 > 1e-3 {
            parts.push(Part { from: last, to, share: ((end - last as f64).min(1.0).min(size) / size) as f32 });
        }
    }
    parts
}

/// INTER_AREA when the image shrinks in both directions by any factor: each output is the mean of the area it covers.
fn shrink<T: Copy>(
    data: &[T],
    (width, height, channels): (usize, usize, usize),
    (new_width, new_height): (usize, usize),
    to_f32: impl Fn(T) -> f32,
    from_f32: impl Fn(f32) -> T,
) -> Vec<T> {
    let columns = parts(width, new_width);
    let stride = new_width * channels;
    let mut out = Vec::with_capacity(stride * new_height);
    // Both rows have room after the last pixel, so that four values can be read and written from any pixel on.
    let mut values = vec![0f32; width * channels + 3];
    let (mut row, mut sums) = (vec![0f32; stride + 3], vec![0f32; stride]);
    let mut current = 0;
    let mut row_of = None;
    for part in parts(height, new_height) {
        // A row that is part of two outputs is only shrunk once.
        if row_of.replace(part.from) != Some(part.from) {
            on_its_own(|| {
                for (v, &s) in values.iter_mut().zip(&data[part.from * width * channels..][..width * channels]) {
                    *v = to_f32(s);
                }
                match channels {
                    1 => {
                        for parts in columns.chunk_by(|a, b| a.to == b.to) {
                            row[parts[0].to] = parts.iter().fold(0.0, |sum, c| sum + values[c.from] * c.share);
                        }
                    }
                    3 => {
                        for parts in columns.chunk_by(|a, b| a.to == b.to) {
                            let mut pixel = F32x4::all(0.0);
                            for c in parts {
                                pixel = pixel + F32x4::new(load(&values, c.from * 3)) * F32x4::all(c.share);
                            }
                            row[parts[0].to * 3..][..4].copy_from_slice(&pixel.values());
                        }
                    }
                    n => panic!("{n} channels"),
                }
            });
        }
        if part.to != current {
            out.extend(sums.iter().map(|&s| from_f32(s)));
            sums.fill(0.0);
            current = part.to;
        }
        for (s, &r) in sums.iter_mut().zip(&row) {
            *s += part.share * r;
        }
    }
    out.extend(sums.iter().map(|&s| from_f32(s)));
    out
}

/// INTER_AREA when each output is the mean of `sx` x `sy` whole inputs.
fn shrink_whole<T: Copy, S: Copy + Default + std::ops::AddAssign>(
    data: &[T],
    (width, height, channels): (usize, usize, usize),
    (sx, sy): (usize, usize),
    add: impl Fn(S, T) -> S,
    mean: impl Fn(S) -> T,
) -> Vec<T> {
    let (new_width, new_height) = (width / sx, height / sy);
    let mut out = Vec::with_capacity(new_width * new_height * channels);
    let mut sums = vec![S::default(); new_width * channels];
    for y in 0..new_height {
        sums.fill(S::default());
        for row in data[y * sy * width * channels..].chunks_exact(width * channels).take(sy) {
            for (target, block) in sums.chunks_exact_mut(channels).zip(row.chunks_exact(sx * channels)) {
                for pixel in block.chunks_exact(channels) {
                    for (t, &v) in target.iter_mut().zip(pixel) {
                        *t = add(*t, v);
                    }
                }
            }
        }
        out.extend(sums.iter().map(|&s| mean(s)));
    }
    out
}

/// resize with INTER_LINEAR.
pub fn resize_linear(image: &Image, width: usize, height: usize) -> Image {
    let (from, to) = ((image.width, image.height), (width, height));
    if from == to {
        return image.clone();
    }
    // OpenCV takes the mean here too.
    if whole_scales(from, to) == Some((2, 2)) {
        return resize_area(image, width, height);
    }
    interpolate_u8(image, between(image.width, width), between(image.height, height))
}

/// A part of `resize_linear`'s result, without computing the rest of it.
pub fn resize_linear_part(image: &Image, width: usize, height: usize, part: Rect) -> Image {
    let (from, to) = ((image.width, image.height), (width, height));
    if from == to || whole_scales(from, to) == Some((2, 2)) {
        return resize_linear(image, width, height).crop(part);
    }
    let columns = between(image.width, width)[part.x as usize..][..part.width as usize].to_vec();
    let rows = between(image.height, height)[part.y as usize..][..part.height as usize].to_vec();
    interpolate_u8(image, columns, rows)
}

/// resize with INTER_AREA.
pub fn resize_area(image: &Image, width: usize, height: usize) -> Image {
    let (from, to) = ((image.width, image.height), (width, height));
    if from == to {
        return image.clone();
    }
    if scale(from.0, width) < 1.0 || scale(from.1, height) < 1.0 {
        return interpolate_u8(image, between_area(from.0, width), between_area(from.1, height));
    }
    let size = (image.width, image.height, image.channels);
    let data = match whole_scales(from, to) {
        Some((2, 2)) => shrink_whole(&image.data, size, (2, 2), |s, v| s + v as u32, |s: u32| ((s + 2) >> 2) as u8),
        Some(scales) => {
            let share = 1.0 / (scales.0 * scales.1) as f32;
            shrink_whole(&image.data, size, scales, |s, v| s + v as u32, |s: u32| round_u8(s as f32 * share))
        }
        None => shrink(&image.data, size, to, |v| v as f32, round_u8),
    };
    Image::new(width, height, image.channels, data)
}

/// resize with INTER_LINEAR for single precision, as OpenCV's own code does it: on x86, Intel's IPP takes its place and
/// rounds the positions, which moves the values by up to 1.5e-4 of the range on a page.
pub fn resize_linear_float(image: &FloatImage, width: usize, height: usize) -> FloatImage {
    let (from, to) = ((image.width, image.height), (width, height));
    if from == to {
        return image.clone();
    }
    interpolate_float(image, width, height, between(from.0, width), between(from.1, height))
}

/// resize with INTER_AREA for single precision.
pub fn resize_area_float(image: &FloatImage, width: usize, height: usize) -> FloatImage {
    let (from, to) = ((image.width, image.height), (width, height));
    if from == to {
        return image.clone();
    }
    if scale(from.0, width) < 1.0 || scale(from.1, height) < 1.0 {
        return interpolate_float(image, width, height, between_area(from.0, width), between_area(from.1, height));
    }
    let size = (image.width, image.height, image.channels);
    let data = match whole_scales(from, to) {
        Some(scales) => {
            let share = 1.0 / (scales.0 * scales.1) as f32;
            shrink_whole(&image.data, size, scales, |s: f32, v| s + v, |s| s * share)
        }
        None => shrink(&image.data, size, to, |v| v, |s| s),
    };
    FloatImage::new(width, height, image.channels, data)
}
