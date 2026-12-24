//! getPerspectiveTransform, and warpPerspective with INTER_CUBIC (modules/geometry/src/geometry.cpp and
//! modules/imgproc/src/imgwarp.cpp, warp_kernels.simd.hpp).
use crate::simd::{load, F32x4};
use crate::{on_its_own, Image};

/// A 3x3 matrix, row by row.
pub type Matrix = [f64; 9];

/// The matrix that takes four points to four others, or None when they allow none, e.g. three on a line.
pub fn get_perspective_transform(from: &[[f32; 2]; 4], to: &[[f32; 2]; 4]) -> Option<Matrix> {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        let ([x, y], [u, v]) = (from[i], to[i]);
        // OpenCV multiplies in single precision here.
        a[i] = [x as f64, y as f64, 1.0, 0.0, 0.0, 0.0, -(x * u) as f64, -(y * u) as f64, u as f64];
        a[i + 4] = [0.0, 0.0, 0.0, x as f64, y as f64, 1.0, -(x * v) as f64, -(y * v) as f64, v as f64];
    }
    for i in 0..8 {
        let mut pivot = i;
        for j in i + 1..8 {
            if a[j][i].abs() > a[pivot][i].abs() {
                pivot = j;
            }
        }
        if a[pivot][i].abs() < f64::EPSILON * 100.0 {
            return None;
        }
        a.swap(i, pivot);
        let d = -1.0 / a[i][i];
        for j in i + 1..8 {
            let alpha = a[j][i] * d;
            for k in i + 1..9 {
                a[j][k] += alpha * a[i][k];
            }
        }
    }
    let mut m = [1.0; 9];
    for i in (0..8).rev() {
        let mut s = a[i][8];
        for k in i + 1..8 {
            s -= a[i][k] * m[k];
        }
        m[i] = s / a[i][i];
    }
    Some(m)
}

pub fn invert_matrix(m: &Matrix) -> Option<Matrix> {
    let [a, b, c, d, e, f, g, h, i] = *m;
    let determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if determinant == 0.0 {
        return None;
    }
    let s = 1.0 / determinant;
    Some([
        (e * i - f * h) * s,
        (c * h - b * i) * s,
        (b * f - c * e) * s,
        (f * g - d * i) * s,
        (a * i - c * g) * s,
        (c * d - a * f) * s,
        (d * h - e * g) * s,
        (b * g - a * h) * s,
        (a * e - b * d) * s,
    ])
}

/// The matrix that does what `b` does and then what `a` does.
pub fn multiply_matrices(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| (0..3).map(|k| a[i / 3 * 3 + k] * b[3 * k + i % 3]).sum())
}

/// Where a matrix takes a point.
pub fn transform_point(m: &Matrix, x: f64, y: f64) -> (f64, f64) {
    let w = m[6] * x + m[7] * y + m[8];
    ((m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w)
}

/// These two avoid calls into the C library, which x86 without SSE 4.1 needs for the plain ones.
fn floor(v: f32) -> i32 {
    let i = v as i32;
    i - (v < i as f32) as i32
}

/// Rounds to the nearest value, halves to the even one, within 0..=255.
fn round(v: f32) -> u8 {
    // From this number on, single precision has no fractions left, so that the sum is rounded.
    const WHOLE: f32 = 8_388_608.0;
    ((v.clamp(0.0, 255.0) + WHOLE).to_bits() - WHOLE.to_bits()) as u8
}

/// The weights of four neighbouring pixels, for four points that are `a` of the way from the second to the third.
fn cubic(a: [f32; 4]) -> [[f32; 4]; 4] {
    const A: f32 = -0.75;
    let (a, one, f) = (F32x4::new(a), F32x4::all(1.0), F32x4::all(A));
    let b = one - a;
    let w0 = f * a * (b * b);
    let w3 = f * (a * a) * b;
    let w1 = a * a * (F32x4::all(A + 2.0) * a - F32x4::all(A + 3.0)) + one;
    [w0, w1, one - w0 - w1 - w3, w3].map(F32x4::values)
}

/// warpPerspective with INTER_CUBIC for a gray image, black outside the image. `back` takes the points of the new image
/// to the old one, as with WARP_INVERSE_MAP. Coordinates are in single precision, as in OpenCV.
pub fn warp_perspective_cubic(image: &Image, back: &Matrix, width: usize, height: usize) -> Image {
    assert_eq!(image.channels, 1);
    let m = back.map(|v| v as f32);
    let (w, h) = (image.width as i32, image.height as i32);
    let limit = |v: f32, size: i32| {
        let size = size.max(16) as f32;
        // Not `max` and `min`, which are slow calls in WASM.
        let v = if v > -size { v } else { -size };
        if v < size * 2.0 {
            v
        } else {
            size * 2.0
        }
    };
    let mut out = Image::filled(width, height, 1, 0);
    let warp_row = |y: usize, target: &mut [u8]| {
        let row = [0, 3, 6].map(|i| (y as f32 * m[i + 1] + m[i + 2]) as f64);
        for (block, targets) in target.chunks_mut(4).enumerate() {
            let mut places = [[0f32; 4]; 2];
            for n in 0..4 {
                let x = (4 * block + n) as f64;
                let z = 1.0 / (row[2] + m[6] as f64 * x);
                places[0][n] = limit(((row[0] + m[0] as f64 * x) * z) as f32, w);
                places[1][n] = limit(((row[1] + m[3] as f64 * x) * z) as f32, h);
            }
            let [px, py] = places;
            let (fx, fy) = (px.map(floor), py.map(floor));
            let wx = cubic([0, 1, 2, 3].map(|n| px[n] - fx[n] as f32));
            let wy = cubic([0, 1, 2, 3].map(|n| py[n] - fy[n] as f32));
            for (n, target) in targets.iter_mut().enumerate() {
                let (left, top) = (fx[n] - 1, fy[n] - 1);
                // The sums of each column.
                let mut columns = F32x4::all(0.0);
                if left >= 0 && top >= 0 && left + 3 < w && top + 3 < h {
                    let start = top as usize * image.width + left as usize;
                    for (r, wy) in wy.iter().enumerate() {
                        let pixels = F32x4::from_bytes(load(&image.data, start + r * image.width));
                        columns = columns + pixels * F32x4::all(wy[n]);
                    }
                } else if left + 4 > 0 && top + 4 > 0 && left < w && top < h {
                    for r in (0..4).filter(|r| (0..h).contains(&(top + r))) {
                        let row = image.row((top + r) as usize);
                        let pixels = [0, 1, 2, 3].map(|i| row.get((left + i) as usize).copied().unwrap_or(0));
                        columns = columns + F32x4::from_bytes(pixels) * F32x4::all(wy[r as usize][n]);
                    }
                }
                let [a, b, c, d] = columns.values();
                *target = round(a * wx[0][n] + b * wx[1][n] + c * wx[2][n] + d * wx[3][n]);
            }
        }
    };
    for y in 0..height {
        on_its_own(|| warp_row(y, out.row_mut(y)));
    }
    out
}

/// A gray image made of points of another one, with the interpolation of `warp_perspective_cubic`. `place` says where
/// a pixel of the new image is in the old one, which is taken to go on beyond its edges. Not a function of OpenCV.
pub fn warp_cubic(image: &Image, width: usize, height: usize, place: impl Fn(usize, usize) -> (f32, f32)) -> Image {
    assert_eq!(image.channels, 1);
    let mut out = Image::filled(width, height, 1, 0);
    if image.width < 4 || image.height < 4 {
        return out;
    }
    // Four pixels around each point must exist.
    let limits = [image.width, image.height].map(|size| (size - 3) as f32);
    // Unlike `clamp`, takes NaN to a pixel that exists.
    let within = |v: f32, limit: f32| {
        if v > 1.0 {
            if v < limit {
                v
            } else {
                limit
            }
        } else {
            1.0
        }
    };
    let warp_row = |y: usize, target: &mut [u8]| {
        for (block, targets) in target.chunks_mut(4).enumerate() {
            let mut places = [[1f32; 4]; 2];
            for n in 0..targets.len() {
                let (px, py) = place(4 * block + n, y);
                (places[0][n], places[1][n]) = (within(px, limits[0]), within(py, limits[1]));
            }
            let [px, py] = places;
            let wx = cubic(px.map(|v| v - v as i32 as f32));
            let wy = cubic(py.map(|v| v - v as i32 as f32));
            for (n, target) in targets.iter_mut().enumerate() {
                let start = (py[n] as usize - 1) * image.width + px[n] as usize - 1;
                let mut columns = F32x4::all(0.0);
                for (r, wy) in wy.iter().enumerate() {
                    let pixels = F32x4::from_bytes(load(&image.data, start + r * image.width));
                    columns = columns + pixels * F32x4::all(wy[n]);
                }
                let [a, b, c, d] = columns.values();
                *target = round(a * wx[0][n] + b * wx[1][n] + c * wx[2][n] + d * wx[3][n]);
            }
        }
    };
    for y in 0..height {
        on_its_own(|| warp_row(y, out.row_mut(y)));
    }
    out
}
