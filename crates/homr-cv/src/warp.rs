//! getAffineTransform, invertAffineTransform, boundingRect for points in single precision
//! (modules/geometry/src/geometry.cpp), warpAffine and remap (modules/imgproc/src/imgwarp.cpp).
use crate::clahe::round_u8;
use crate::{FloatImage, Image, Rect};

/// A 2 x 3 matrix, row by row: x' = m[0] x + m[1] y + m[2], y' = m[3] x + m[4] y + m[5].
pub type Affine = [f64; 6];

/// The matrix that takes three points to three others. All zeros when the first three lie on one line, as in OpenCV.
pub fn get_affine_transform(from: &[(f32, f32); 3], to: &[(f32, f32); 3]) -> Affine {
    // Rows for x', then for y', with the result in the last column.
    let mut a = [[0f64; 7]; 6];
    for i in 0..3 {
        let (x, y) = (from[i].0 as f64, from[i].1 as f64);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, to[i].0 as f64];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, to[i].1 as f64];
    }
    // OpenCV's LU decomposition, step by step, for the same rounding.
    for i in 0..6 {
        let mut pivot = i;
        for j in i + 1..6 {
            if a[j][i].abs() > a[pivot][i].abs() {
                pivot = j;
            }
        }
        if a[pivot][i].abs() < f64::EPSILON * 100.0 {
            return [0.0; 6];
        }
        a.swap(i, pivot);
        let d = -1.0 / a[i][i];
        let pivot_row = a[i];
        for row in &mut a[i + 1..] {
            let alpha = row[i] * d;
            for k in i + 1..7 {
                row[k] += alpha * pivot_row[k];
            }
        }
    }
    let mut m = [0f64; 6];
    for i in (0..6).rev() {
        let mut s = a[i][6];
        for k in i + 1..6 {
            s -= a[i][k] * m[k];
        }
        m[i] = s / a[i][i];
    }
    m
}

pub fn invert_affine_transform(m: &Affine) -> Affine {
    let d = m[0] * m[4] - m[1] * m[3];
    let d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let (a11, a22, a12, a21) = (m[4] * d, m[0] * d, -m[1] * d, -m[3] * d);
    [a11, a12, -a11 * m[2] - a12 * m[5], a21, a22, -a21 * m[2] - a22 * m[5]]
}

/// boundingRect for points in single precision: the whole pixels that contain them.
pub fn bounding_rect_float(points: &[(f32, f32)]) -> Rect {
    let Some(&(x, y)) = points.first() else { return Rect::default() };
    let (mut left, mut top, mut right, mut bottom) = (x, y, x, y);
    for &(x, y) in points {
        (left, right) = (left.min(x), right.max(x));
        (top, bottom) = (top.min(y), bottom.max(y));
    }
    let [left, top, right, bottom] = [left, top, right, bottom].map(|v| v.floor() as i32);
    let size = |from: i32, to: i32| (to as i64 - from as i64 + 1).min(i32::MAX as i64) as i32;
    Rect { x: left, y: top, width: size(left, right), height: size(top, bottom) }
}

/// a * b + c rounded once, as the processor's fused multiply-add. In double precision the product is exact, and
/// WASM has no such instruction.
fn multiply_add(a: f32, b: f32, c: f32) -> f32 {
    (a as f64 * b as f64 + c as f64) as f32
}

/// warpAffine with INTER_LINEAR (INTER_AREA is the same there) and BORDER_CONSTANT for a gray image. The matrix takes
/// points of the image to points of the result.
///
/// OpenCV leaves this to Intel's IPP on x86. IPP takes positions in single precision when the matrix shears or turns
/// and the position lies inside the image, else only their fraction; this decides how halves are rounded.
pub fn warp_affine(image: &Image, m: &Affine, width: usize, height: usize, border: u8) -> Image {
    assert_eq!(image.channels, 1);
    let m = invert_affine_transform(m);
    let straight = m[1] == 0.0 && m[3] == 0.0;
    let (w, h) = (image.width as i64, image.height as i64);
    let (right, bottom) = (image.width as f64 - 1.0, image.height as f64 - 1.0);
    let pixel = |x: i64, y: i64| {
        let inside = x >= 0 && y >= 0 && x < w && y < h;
        (if inside { image.data[(y * w + x) as usize] } else { border }) as f32
    };
    let mut out = Image::filled(width, height, 1, border);
    if width == 0 {
        return out;
    }
    for (y, row) in out.data.chunks_exact_mut(width).enumerate() {
        let start = (y as f64 * m[1] + m[2], y as f64 * m[4] + m[5]);
        for (x, target) in row.iter_mut().enumerate() {
            let (mut sx, mut sy) = (start.0 + x as f64 * m[0], start.1 + x as f64 * m[3]);
            if !(sx > -1.0 && sy > -1.0 && sx < right + 1.0 && sy < bottom + 1.0) {
                continue;
            }
            if !straight && sx >= 0.0 && sy >= 0.0 && sx <= right && sy <= bottom {
                (sx, sy) = (sx as f32 as f64, sy as f32 as f64);
            }
            let (left, top) = (sx.floor(), sy.floor());
            let (fx, fy) = ((sx - left) as f32, (sy - top) as f32);
            let (ix, iy) = (left as i64, top as i64);
            let (p00, p01) = (pixel(ix, iy), pixel(ix + 1, iy));
            let (p10, p11) = (pixel(ix, iy + 1), pixel(ix + 1, iy + 1));
            let upper = multiply_add(fx, p01 - p00, p00);
            let lower = multiply_add(fx, p11 - p10, p10);
            *target = round_u8(multiply_add(fy, lower - upper, upper));
        }
    }
    out
}

/// remap with INTER_LINEAR and BORDER_CONSTANT: each output takes the value at its place in the maps, which have
/// `width` columns. Any number of channels, where OpenCV allows four. (With
/// exactly two channels, OpenCV rounds the places to 1/32 of a pixel, which this does not; homr never does that.)
pub fn remap(image: &FloatImage, map_x: &[f32], map_y: &[f32], width: usize, border: f32) -> FloatImage {
    assert_eq!(map_x.len(), map_y.len());
    let channels = image.channels;
    let height = map_x.len().checked_div(width).unwrap_or(0);
    let (w, h) = (image.width as i64, image.height as i64);
    let mut out = FloatImage::filled(width, height, channels, border);
    let outside = vec![border; channels];
    let pixel = |x: i64, y: i64| {
        let inside = x >= 0 && y >= 0 && x < w && y < h;
        if inside {
            &image.data[(y * w + x) as usize * channels..][..channels]
        } else {
            &outside[..]
        }
    };
    for (target, (&x, &y)) in out.data.chunks_exact_mut(channels).zip(map_x.iter().zip(map_y)) {
        let (left, top) = (x.floor(), y.floor());
        let (fx, fy) = (x - left, y - top);
        let (ix, iy) = (left as i32 as i64, top as i32 as i64);
        if ix < -1 || iy < -1 || ix >= w || iy >= h {
            continue;
        }
        let (p00, p01, p10, p11) = (pixel(ix, iy), pixel(ix + 1, iy), pixel(ix, iy + 1), pixel(ix + 1, iy + 1));
        for (c, t) in target.iter_mut().enumerate() {
            let upper = p00[c] + fx * (p01[c] - p00[c]);
            let lower = p10[c] + fx * (p11[c] - p10[c]);
            *t = upper + fy * (lower - upper);
        }
    }
    out
}
