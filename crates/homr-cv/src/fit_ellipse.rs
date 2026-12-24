//! fitEllipse (modules/geometry/src/shapedescr.cpp), with the parts of modules/core/src/lapack.cpp and lda.cpp it
//! stands on. Computed in the same order as OpenCV does, as nearly singular cases are common among small shapes.
use crate::polygon::to_f64;
use crate::{Point, RotatedRect};
use std::f64::consts::PI;

const FLT_EPSILON: f64 = f32::EPSILON as f64;

/// OpenCV's random numbers. Where points fit no single ellipse, fitEllipse shifts them at random and tries again. OpenCV
/// has one generator for all calls, so results depend on the calls before: start one with `default()` for each page,
/// as a fresh process does.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Default for Rng {
    fn default() -> Self {
        Rng(0xffff_ffff)
    }
}

impl Rng {
    /// As cv2.setRNGSeed.
    pub fn new(seed: u32) -> Self {
        Rng(if seed == 0 { 0xffff_ffff } else { seed as u64 })
    }

    fn uniform(&mut self, low: f32, high: f32) -> f32 {
        self.0 = (self.0 as u32 as u64).wrapping_mul(4164903690).wrapping_add(self.0 >> 32);
        self.0 as u32 as f32 * 2.328_306_4e-10 * (high - low) + low
    }

    fn offset(&mut self, eps: f32) -> (f32, f32) {
        // Microsoft's compiler, which built OpenCV for Windows, evaluates arguments from the last one.
        let y = self.uniform(-eps, eps);
        (self.uniform(-eps, eps), y)
    }
}

/// The ellipse that fits the points best, as the rectangle around it. OpenCV refuses fewer than five points.
pub fn fit_ellipse(points: &[Point], rng: &mut Rng) -> RotatedRect {
    assert!(points.len() >= 5, "There should be at least 5 points to fit the ellipse");
    let points: Vec<(f32, f32)> = points.iter().map(|p| (p.x as f32, p.y as f32)).collect();
    let direct = if points.len() == 5 { fit_direct(&points, rng) } else { None };
    direct.unwrap_or_else(|| fit_least_squares(points, rng))
}

fn rotated_rect(center: (f32, f32), size: (f32, f32), angle: f32) -> RotatedRect {
    RotatedRect { center: to_f64(center), size: to_f64(size), angle: angle as f64 }
}

fn fit_least_squares(mut points: Vec<(f32, f32)>, rng: &mut Rng) -> RotatedRect {
    let n = points.len();
    let sum = points.iter().fold((0f32, 0f32), |c, p| (c.0 + p.0, c.1 + p.1));
    let c = (sum.0 / n as f32, sum.1 / n as f32);
    let s = points.iter().fold(0f64, |s, p| s + ((p.0 - c.0).abs() + (p.1 - c.1).abs()) as f64);
    let scale = 100.0 / s.max(FLT_EPSILON);
    let scaled = |points: &[(f32, f32)]| -> Vec<(f64, f64)> {
        points.iter().map(|p| ((p.0 - c.0) as f64 * scale, (p.1 - c.1) as f64 * scale)).collect()
    };
    let column = |points: &[(f64, f64)], f: &dyn Fn(f64, f64) -> f64| points.iter().map(|&(x, y)| f(x, y)).collect();

    // A first fit of the general form: five parameters.
    let general = |points: &[(f64, f64)]| {
        svd(vec![
            column(points, &|x, _| -x * x),
            column(points, &|_, y| -y * y),
            column(points, &|x, y| -x * y),
            column(points, &|x, _| x),
            column(points, &|_, y| y),
        ])
    };
    let mut decomposed = general(&scaled(&points));
    if decomposed.w[0] * FLT_EPSILON > decomposed.w[4] {
        let eps = (s / (n * 2) as f64 * 1e-3) as f32;
        for p in &mut points {
            let offset = rng.offset(eps);
            *p = (p.0 + offset.0, p.1 + offset.1);
        }
        decomposed = general(&scaled(&points));
    }
    let g = decomposed.solve(&vec![10000.0; n]);

    // Its derivatives are zero in the center.
    let center = svd(vec![vec![2.0 * g[0], g[2]], vec![g[2], 2.0 * g[1]]]).solve(&[g[3], g[4]]);
    let (x0, y0) = (center[0], center[1]);

    // A second fit around that center.
    let points = scaled(&points);
    let g = svd(vec![
        column(&points, &|x, _| (x - x0) * (x - x0)),
        column(&points, &|_, y| (y - y0) * (y - y0)),
        column(&points, &|x, y| (x - x0) * (y - y0)),
    ])
    .solve(&vec![1.0; n]);
    let turn = -0.5 * g[2].atan2(g[1] - g[0]);
    let t = if g[2].abs() > 1e-8 { g[2] / (-2.0 * turn).sin() } else { g[1] - g[0] };
    let radius = |v: f64| if v.abs() > 1e-8 { (2.0 / v.abs()).sqrt() } else { v.abs() };
    let (r1, r2) = (radius(g[0] + g[1] - t), radius(g[0] + g[1] + t));

    let center = ((x0 / scale) as f32 + c.0, (y0 / scale) as f32 + c.1);
    let size = ((r1 * 2.0 / scale) as f32, (r2 * 2.0 / scale) as f32);
    if size.0 > size.1 {
        rotated_rect(center, (size.1, size.0), (90.0 + turn * 180.0 / PI) as f32)
    } else {
        // OpenCV sets the angle only when it swaps the sides.
        rotated_rect(center, size, 0.0)
    }
}

struct Svd {
    w: Vec<f64>,
    /// The left vectors, one after the other.
    u: Vec<Vec<f64>>,
    vt: Vec<Vec<f64>>,
}

/// Singular values by one-sided Jacobi rotations, of a matrix given by its columns.
fn svd(mut a: Vec<Vec<f64>>) -> Svd {
    let n = a.len();
    let m = a[0].len();
    const EPS: f64 = f64::EPSILON * 10.0;
    let square = |row: &[f64]| row.iter().fold(0.0, |s, v| s + v * v);
    let mut w: Vec<f64> = a.iter().map(|row| square(row)).collect();
    let mut vt: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|k| (i == k) as u8 as f64).collect()).collect();
    fn rotate(rows: &mut [Vec<f64>], i: usize, j: usize, c: f64, s: f64) {
        let (head, tail) = rows.split_at_mut(j);
        for (x, y) in head[i].iter_mut().zip(&mut tail[0]) {
            (*x, *y) = (c * *x + s * *y, -s * *x + c * *y);
        }
    }
    for _ in 0..m.max(30) {
        let mut changed = false;
        for i in 0..n - 1 {
            for j in i + 1..n {
                let p = a[i].iter().zip(&a[j]).fold(0.0, |p, (x, y)| p + x * y);
                if p.abs() <= EPS * (w[i] * w[j]).sqrt() {
                    continue;
                }
                let p = p * 2.0;
                let beta = w[i] - w[j];
                let gamma = hypot(p, beta);
                let (c, s);
                if beta < 0.0 {
                    s = ((gamma - beta) * 0.5 / gamma).sqrt();
                    c = p / (gamma * s * 2.0);
                } else {
                    c = ((gamma + beta) / (gamma * 2.0)).sqrt();
                    s = p / (gamma * c * 2.0);
                }
                rotate(&mut a, i, j, c, s);
                rotate(&mut vt, i, j, c, s);
                (w[i], w[j]) = (square(&a[i]), square(&a[j]));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (w, row) in w.iter_mut().zip(&a) {
        *w = square(row).sqrt();
    }
    for i in 0..n - 1 {
        let largest = (i + 1..n).fold(i, |j, k| if w[j] < w[k] { k } else { j });
        w.swap(i, largest);
        a.swap(i, largest);
        vt.swap(i, largest);
    }
    // For a value of zero OpenCV makes up a vector here; `solve` leaves such values out.
    for (w, row) in w.iter().zip(&mut a) {
        let s = if *w > f64::MIN_POSITIVE { 1.0 / w } else { 0.0 };
        row.iter_mut().for_each(|v| *v *= s);
    }
    Svd { w, u: a, vt }
}

fn hypot(a: f64, b: f64) -> f64 {
    let (a, b) = (a.abs(), b.abs());
    if a > b {
        a * (1.0 + (b / a) * (b / a)).sqrt()
    } else if b > 0.0 {
        b * (1.0 + (a / b) * (a / b)).sqrt()
    } else {
        0.0
    }
}

impl Svd {
    /// The least squares solution for the right side `b`.
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let threshold = self.w.iter().sum::<f64>() * (f64::EPSILON * 2.0);
        let mut x = vec![0.0; self.w.len()];
        for ((&w, u), v) in self.w.iter().zip(&self.u).zip(&self.vt) {
            if w.abs() <= threshold {
                continue;
            }
            let s = u.iter().zip(b).fold(0.0, |s, (u, b)| s + u * b) * (1.0 / w);
            for (x, v) in x.iter_mut().zip(v) {
                *x += s * v;
            }
        }
        x
    }
}

/// fitEllipseDirect: always an ellipse, never a hyperbola. None where the points allow none.
fn fit_direct(points: &[(f32, f32)], rng: &mut Rng) -> Option<RotatedRect> {
    let n = points.len() as f64;
    let sum = points.iter().fold((0f64, 0f64), |c, p| (c.0 + p.0 as f64, c.1 + p.1 as f64));
    let c = (sum.0 / n, sum.1 / n);
    let s = points.iter().fold(0f64, |s, p| s + ((p.0 as f64 - c.0).abs() + (p.1 as f64 - c.1).abs()));
    let scale = 100.0 / s.max(FLT_EPSILON);
    let mut eps = 0f32;
    for _ in 0..2 {
        let rows: Vec<[f64; 6]> = points
            .iter()
            .map(|p| {
                let offset = rng.offset(eps);
                let x = ((p.0 + offset.0) as f64 - c.0) * scale;
                let y = ((p.1 + offset.1) as f64 - c.1) * scale;
                [x * x, x * y, y * y, x, y, 1.0]
            })
            .collect();
        eps = (s / (n * 2.0) * 1e-2) as f32;
        let mut d = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                d[i][j] = rows.iter().fold(0.0, |s, r| s + r[i] * r[j]) * (1.0 / n);
            }
        }
        // The linear parameters as a function of the quadratic ones, times `ts`.
        let mut t = [[0.0; 3]; 3];
        for (i, d_i) in d.iter().enumerate().take(3) {
            t[0][i] = d_i[5] * d[3][5] * d[4][4] - d_i[5] * d[3][4] * d[4][5] - d_i[4] * d[3][5] * d[5][4]
                + d_i[3] * d[4][5] * d[5][4]
                + d_i[4] * d[3][4] * d[5][5]
                - d_i[3] * d[4][4] * d[5][5];
            t[1][i] = d_i[5] * d[3][3] * d[4][5] - d_i[5] * d[3][5] * d[4][3] + d_i[4] * d[3][5] * d[5][3]
                - d_i[3] * d[4][5] * d[5][3]
                - d_i[4] * d[3][3] * d[5][5]
                + d_i[3] * d[4][3] * d[5][5];
            t[2][i] = d_i[5] * d[3][4] * d[4][3] - d_i[5] * d[3][3] * d[4][4] - d_i[4] * d[3][4] * d[5][3]
                + d_i[3] * d[4][4] * d[5][3]
                + d_i[4] * d[3][3] * d[5][4]
                - d_i[3] * d[4][3] * d[5][4];
        }
        let ts = -(d[3][5] * d[4][4] * d[5][3]) + d[3][4] * d[4][5] * d[5][3] + d[3][5] * d[4][3] * d[5][4]
            - d[3][3] * d[4][5] * d[5][4]
            - d[3][4] * d[4][3] * d[5][5]
            + d[3][3] * d[4][4] * d[5][5];
        if ts.abs() < f64::EPSILON {
            continue;
        }
        let mut m = [[0.0; 3]; 3];
        for i in 0..3 {
            let reduced = |row: usize| (d[row][3] * t[0][i] + d[row][4] * t[1][i] + d[row][5] * t[2][i]) / ts;
            m[0][i] = (d[2][i] + reduced(2)) / 2.0;
            m[1][i] = -d[1][i] - reduced(1);
            m[2][i] = (d[0][i] + reduced(0)) / 2.0;
        }
        let Some(vectors) = eigenvectors(m) else { continue };
        // The one with 4ac - b^2 > 0 is an ellipse.
        let condition = vectors.map(|v| 4.0 * v[0] * v[2] - v[1] * v[1]);
        let i = if condition[0] < condition[1] {
            if condition[1] < condition[2] {
                2
            } else {
                1
            }
        } else if condition[0] < condition[2] {
            2
        } else {
            0
        };
        let v = vectors[i];
        let square = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if condition[i] > 1e-6 * square {
            return Some(from_direct(v, square.sqrt(), &t, ts, scale, c));
        }
    }
    None
}

fn from_direct(v: [f64; 3], norm: f64, t: &[[f64; 3]; 3], ts: f64, scale: f64, c: (f64, f64)) -> RotatedRect {
    let negative = v.iter().filter(|&&v| v < 0.0).count();
    let norm = if negative % 2 == 1 { -norm } else { norm };
    let p = v.map(|v| v / norm);
    let q = [0, 1, 2].map(|i| (t[i][0] * p[0] + t[i][1] * p[1] + t[i][2] * p[2]) / ts);
    let u1 = p[2] * q[0] * q[0] - p[1] * q[0] * q[1] + p[0] * q[1] * q[1] + p[1] * p[1] * q[2];
    let u2 = p[0] * p[2] * q[2];
    let l1 = (p[1] * p[1] + (p[0] - p[2]) * (p[0] - p[2])).sqrt();
    let l2 = p[0] + p[2];
    let l3 = p[1] * p[1] - 4.0 * p[0] * p[2];
    let center = (
        ((2.0 * p[2] * q[0] - p[1] * q[1]) / l3 / scale + c.0) as f32,
        ((2.0 * p[0] * q[1] - p[1] * q[0]) / l3 / scale + c.1) as f32,
    );
    let root2 = 2f64.sqrt();
    let a = root2 * ((u1 - 4.0 * u2) / ((l1 - l2) * l3)).sqrt() / scale;
    let b = root2 * (-((u1 - 4.0 * u2) / ((l1 + l2) * l3))).sqrt() / scale;
    let theta = if p[1] != 0.0 {
        PI / 2.0 + 0.5 * p[1].atan2(p[0] - p[2])
    } else if p[0] < p[2] {
        0.0
    } else {
        PI / 2.0
    };
    let size = ((2.0 * a) as f32, (2.0 * b) as f32);
    if size.0 > size.1 {
        rotated_rect(center, (size.1, size.0), ((90.0 + theta * 180.0 / PI) % 180.0) as f32)
    } else {
        rotated_rect(center, size, ((theta * 180.0 / PI) % 180.0) as f32)
    }
}

type Matrix = [[f64; 3]; 3];

/// eigenNonSymmetric for three rows: the eigenvectors, those of the largest eigenvalues first. None if the values
/// don't converge, where OpenCV raises an error.
fn eigenvectors(mut h: Matrix) -> Option<Matrix> {
    let mut v = reduce_to_hessenberg(&mut h);
    let values = reduce_to_schur(&mut h, &mut v)?;
    // OpenCV sorts upwards and then turns the order around, equal ones too.
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    order.reverse();
    Some(order.map(|j| [0, 1, 2].map(|i| v[i][j])))
}

/// One Householder step is enough for three rows (EISPACK's orthes and ortran). Returns the transformation.
fn reduce_to_hessenberg(h: &mut Matrix) -> Matrix {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let scale = 0.0 + h[1][0].abs() + h[2][0].abs();
    if scale == 0.0 {
        return v;
    }
    let mut ort = [0.0, h[1][0] / scale, h[2][0] / scale];
    let squares = ort[2] * ort[2] + ort[1] * ort[1];
    let g = if ort[1] > 0.0 { -squares.sqrt() } else { squares.sqrt() };
    let half = squares - ort[1] * g;
    ort[1] -= g;
    for j in 1..3 {
        let f = (ort[2] * h[2][j] + ort[1] * h[1][j]) / half;
        for i in 1..3 {
            h[i][j] -= f * ort[i];
        }
    }
    for row in h.iter_mut() {
        let f = (ort[2] * row[2] + ort[1] * row[1]) / half;
        for j in 1..3 {
            row[j] -= f * ort[j];
        }
    }
    ort[1] *= scale;
    h[1][0] = scale * g;
    if h[1][0] != 0.0 {
        ort[2] = h[2][0];
        for j in 1..3 {
            let g = (0.0 + ort[1] * v[1][j] + ort[2] * v[2][j]) / ort[1] / h[1][0];
            for i in 1..3 {
                v[i][j] += g * ort[i];
            }
        }
    }
    v
}

fn complex_div(xr: f64, xi: f64, yr: f64, yi: f64) -> (f64, f64) {
    if yr.abs() > yi.abs() {
        let r = yi / yr;
        let d = yr + r * yi;
        ((xr + r * xi) / d, (xi - r * xr) / d)
    } else {
        let r = yr / yi;
        let d = yi + r * yr;
        ((r * xr + xi) / d, (r * xi - xr) / d)
    }
}

/// EISPACK's hqr2: makes the matrix triangular by QR steps, returns the real parts of the eigenvalues and turns `v` into
/// the eigenvectors.
fn reduce_to_schur(h: &mut Matrix, v: &mut Matrix) -> Option<[f64; 3]> {
    const N: usize = 3;
    const EPS: f64 = f64::EPSILON;
    // Real and imaginary parts.
    let (mut d, mut e) = ([0.0; N], [0.0; N]);
    let mut shift = 0.0;
    let mut norm = 0.0;
    for (i, row) in h.iter().enumerate() {
        for v in &row[i.saturating_sub(1)..] {
            norm += v.abs();
        }
    }
    let mut rest = N;
    let mut rounds = 0;
    while rest > 0 {
        let n1 = rest - 1;
        let mut l = n1;
        while l > 0 && norm >= FLT_EPSILON {
            let s = h[l - 1][l - 1].abs() + h[l][l].abs();
            if h[l][l - 1].abs() < EPS * if s == 0.0 { norm } else { s } {
                break;
            }
            l -= 1;
        }
        if norm < FLT_EPSILON || l == n1 {
            h[n1][n1] += shift;
            (d[n1], e[n1]) = (h[n1][n1], 0.0);
            rest -= 1;
            rounds = 0;
            continue;
        }
        if l + 1 == n1 {
            split_pair(h, v, n1, shift, &mut d, &mut e);
            rest -= 2;
            rounds = 0;
            continue;
        }
        let mut x = h[n1][n1];
        let mut y = h[n1 - 1][n1 - 1];
        let mut w = h[n1][n1 - 1] * h[n1 - 1][n1];
        if rounds == 10 {
            shift += x;
            for (i, row) in h.iter_mut().enumerate().take(n1 + 1) {
                row[i] -= x;
            }
            let s = h[n1][n1 - 1].abs() + h[n1 - 1][n1 - 2].abs();
            (x, y, w) = (0.75 * s, 0.75 * s, -0.4375 * s * s);
        }
        if rounds == 30 {
            let half = (y - x) * 0.5;
            let s = half * half + w;
            if s > 0.0 {
                let s = if y < x { -s.sqrt() } else { s.sqrt() };
                let s = x - w / (half + s);
                for (i, row) in h.iter_mut().enumerate().take(n1 + 1) {
                    row[i] -= s;
                }
                shift += s;
                (x, y, w) = (0.964, 0.964, 0.964);
            }
        }
        rounds += 1;
        if rounds > 1000 * N {
            return None;
        }
        // Only all three rows can be left here, so the step starts in the first one.
        let (z, r, s) = (h[0][0], x - h[0][0], y - h[0][0]);
        let p = (r * s - w) / h[1][0] + h[0][1];
        let q = h[1][1] - z - r - s;
        let r = h[2][1];
        let s = p.abs() + q.abs() + r.abs();
        h[2][0] = 0.0;
        qr_step(h, v, [p / s, q / s, r / s], x);
    }
    if norm >= FLT_EPSILON {
        for n1 in (0..N).rev() {
            if e[n1] == 0.0 {
                back_substitute_real(h, n1, &d, &e, norm);
            } else if e[n1] < 0.0 {
                back_substitute_complex(h, n1, d[n1], e[n1]);
            }
        }
        for j in (0..N).rev() {
            for row in v.iter_mut() {
                row[j] = (0..=j).fold(0.0, |z, k| z + row[k] * h[k][j]);
            }
        }
    }
    Some(d)
}

/// The two eigenvalues of the rows n1 - 1 and n1.
fn split_pair(h: &mut Matrix, v: &mut Matrix, n1: usize, shift: f64, d: &mut [f64; 3], e: &mut [f64; 3]) {
    let w = h[n1][n1 - 1] * h[n1 - 1][n1];
    let p = (h[n1 - 1][n1 - 1] - h[n1][n1]) * 0.5;
    let q = p * p + w;
    let z = q.abs().sqrt();
    h[n1][n1] += shift;
    h[n1 - 1][n1 - 1] += shift;
    let x = h[n1][n1];
    if q < 0.0 {
        (d[n1 - 1], d[n1]) = (x + p, x + p);
        (e[n1 - 1], e[n1]) = (z, -z);
        return;
    }
    let z = if p >= 0.0 { p + z } else { p - z };
    d[n1 - 1] = x + z;
    d[n1] = if z != 0.0 { x - w / z } else { x + z };
    (e[n1 - 1], e[n1]) = (0.0, 0.0);
    let x = h[n1][n1 - 1];
    let s = x.abs() + z.abs();
    let (p, q) = (x / s, z / s);
    let r = (p * p + q * q).sqrt();
    let (p, q) = (p / r, q / r);
    for j in n1 - 1..3 {
        let z = h[n1 - 1][j];
        h[n1 - 1][j] = q * z + p * h[n1][j];
        h[n1][j] = q * h[n1][j] - p * z;
    }
    for row in h.iter_mut().take(n1 + 1).chain(v) {
        let z = row[n1 - 1];
        row[n1 - 1] = q * z + p * row[n1];
        row[n1] = q * row[n1] - p * z;
    }
}

/// A double QR step over all three rows.
fn qr_step(h: &mut Matrix, v: &mut Matrix, [mut p, mut q, mut r]: [f64; 3], mut x: f64) {
    for k in 0..2 {
        let not_last = k == 0;
        if k > 0 {
            (p, q, r) = (h[k][k - 1], h[k + 1][k - 1], 0.0);
            x = p.abs() + q.abs() + r;
            if x != 0.0 {
                (p, q, r) = (p / x, q / x, r / x);
            }
        }
        if x == 0.0 {
            break;
        }
        let root = (p * p + q * q + r * r).sqrt();
        let s = if p < 0.0 { -root } else { root };
        if s == 0.0 {
            continue;
        }
        if k > 0 {
            h[k][k - 1] = -s * x;
        }
        p += s;
        x = p / s;
        let (y, z) = (q / s, r / s);
        (q, r) = (q / p, r / p);
        for j in k..3 {
            let mut f = h[k][j] + q * h[k + 1][j];
            if not_last {
                f += r * h[k + 2][j];
                h[k + 2][j] -= f * z;
            }
            h[k][j] -= f * x;
            h[k + 1][j] -= f * y;
        }
        for row in h.iter_mut().chain(v.iter_mut()) {
            let mut f = x * row[k] + y * row[k + 1];
            if not_last {
                f += z * row[k + 2];
                row[k + 2] -= f * r;
            }
            row[k] -= f;
            row[k + 1] -= f * q;
        }
    }
}

fn back_substitute_real(h: &mut Matrix, n1: usize, d: &[f64; 3], e: &[f64; 3], norm: f64) {
    let p = d[n1];
    let (mut z, mut s) = (f64::NAN, f64::NAN);
    let mut l = n1;
    h[n1][n1] = 1.0;
    for i in (0..n1).rev() {
        let w = h[i][i] - p;
        let r = (l..=n1).fold(0.0, |r, j| r + h[i][j] * h[j][n1]);
        if e[i] < 0.0 {
            (z, s) = (w, r);
            continue;
        }
        l = i;
        if e[i] == 0.0 {
            h[i][n1] = -r / if w != 0.0 { w } else { f64::EPSILON * norm };
        } else {
            let (x, y) = (h[i][i + 1], h[i + 1][i]);
            let q = (d[i] - p) * (d[i] - p) + e[i] * e[i];
            let t = (x * s - z * r) / q;
            h[i][n1] = t;
            h[i + 1][n1] = if x.abs() > z.abs() { (-r - w * t) / x } else { (-s - y * t) / z };
        }
        let t = h[i][n1].abs();
        if (f64::EPSILON * t) * t > 1.0 {
            let inverse = 1.0 / t;
            for row in h.iter_mut().take(n1 + 1).skip(i) {
                row[n1] *= inverse;
            }
        }
    }
}

/// The vectors of a complex pair in the columns n1 - 1 and n1. With three rows there is at most one more eigenvalue,
/// and it is real.
fn back_substitute_complex(h: &mut Matrix, n1: usize, p: f64, q: f64) {
    if h[n1][n1 - 1].abs() > h[n1 - 1][n1].abs() {
        h[n1 - 1][n1 - 1] = q / h[n1][n1 - 1];
        h[n1 - 1][n1] = -(h[n1][n1] - p) / h[n1][n1 - 1];
    } else {
        (h[n1 - 1][n1 - 1], h[n1 - 1][n1]) = complex_div(0.0, -h[n1 - 1][n1], h[n1 - 1][n1 - 1] - p, q);
    }
    h[n1][n1 - 1] = 0.0;
    h[n1][n1] = 1.0;
    for i in (0..n1 - 1).rev() {
        let ra = (n1 - 1..=n1).fold(0.0, |s, j| s + h[i][j] * h[j][n1 - 1]);
        let sa = (n1 - 1..=n1).fold(0.0, |s, j| s + h[i][j] * h[j][n1]);
        (h[i][n1 - 1], h[i][n1]) = complex_div(-ra, -sa, h[i][i] - p, q);
        let t = h[i][n1 - 1].abs().max(h[i][n1].abs());
        if (f64::EPSILON * t) * t > 1.0 {
            for row in h.iter_mut().take(n1 + 1).skip(i) {
                row[n1 - 1] /= t;
                row[n1] /= t;
            }
        }
    }
}
