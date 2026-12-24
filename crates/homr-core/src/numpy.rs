//! What Python and NumPy compute differently from the plain formula, so that the last bits agree too. Python's `round`
//! is `f64::round_ties_even`, its `int` is `f64::trunc`, and `//` of whole numbers is `div_euclid` for a positive
//! divisor.
use std::ops::Add;

/// np.sum: pairwise, in blocks of eight.
pub fn sum(values: &[f64]) -> f64 {
    pairwise_sum(values)
}

fn pairwise_sum<T: Copy + Default + Add<Output = T>>(v: &[T]) -> T {
    let n = v.len();
    if n < 8 {
        return v.iter().fold(T::default(), |s, &x| s + x);
    }
    if n <= 128 {
        let mut r = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]];
        let blocks = v[8..].chunks_exact(8);
        let rest = blocks.remainder();
        for block in blocks {
            for (r, &x) in r.iter_mut().zip(block) {
                *r = *r + x;
            }
        }
        let whole = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return rest.iter().fold(whole, |s, &x| s + x);
    }
    let half = n / 2 - n / 2 % 8;
    pairwise_sum(&v[..half]) + pairwise_sum(&v[half..])
}

/// np.mean; NaN without values.
pub fn mean(values: &[f64]) -> f64 {
    sum(values) / values.len() as f64
}

/// np.std
pub fn std(values: &[f64]) -> f64 {
    let m = mean(values);
    let squares: Vec<f64> = values.iter().map(|v| (v - m) * (v - m)).collect();
    mean(&squares).sqrt()
}

/// np.median; NaN without values.
pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    }
}

/// `a // b` for floats: from the exact remainder, so 1.0 // 0.1 is 9.
pub fn floor_div(a: f64, b: f64) -> f64 {
    let remainder = a % b;
    let mut quotient = (a - remainder) / b;
    if remainder != 0.0 && (b < 0.0) != (remainder < 0.0) {
        quotient -= 1.0;
    }
    if quotient == 0.0 {
        return 0f64.copysign(a / b);
    }
    let floor = quotient.floor();
    if quotient - floor > 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

/// The softmax of one row of a network's output, as homr computes it: in single precision.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum = pairwise_sum(&exp);
    exp.iter().map(|v| v / sum).collect()
}

/// np.interp for one x: linear between the points, constant beyond them. `xp` must rise and hold at least one value.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let last = xp.len() - 1;
    if x.is_nan() {
        return x;
    }
    if x < xp[0] {
        return fp[0];
    }
    let j = xp.partition_point(|&v| v <= x).saturating_sub(1);
    if j == last || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

/// np.linspace for at least two values.
pub fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let step = (stop - start) / (count - 1) as f64;
    let mut values: Vec<f64> = (0..count).map(|i| i as f64 * step + start).collect();
    values[count - 1] = stop;
    values
}

/// np.polyfit(x, y, 1): slope and intercept of the least squares line, for at least one point. NumPy leaves the
/// solution to LAPACK, so only the last bits differ. Without two different x it is the solution closest to zero, too.
pub fn polyfit_line(x: &[f64], y: &[f64]) -> (f64, f64) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    // The columns x and 1, both scaled to length 1, as NumPy does.
    let (scale_x, scale_1) = (dot(x, x).sqrt(), (x.len() as f64).sqrt());
    let first: Vec<f64> = x.iter().map(|v| v / scale_x).collect();
    let one = 1.0 / scale_1;
    // What the second column adds to the first; subtracted twice, as the first time leaves rounding errors.
    let mut along = first.iter().sum::<f64>() * one;
    let mut across: Vec<f64> = first.iter().map(|v| one - along * v).collect();
    let rest = dot(&first, &across);
    across.iter_mut().zip(&first).for_each(|(a, f)| *a -= rest * f);
    along += rest;
    let length = dot(&across, &across).sqrt();
    // The ratio of the singular values, which NumPy compares with this limit.
    let (slope, intercept) = if length / (1.0 + along.abs()) <= x.len() as f64 * f64::EPSILON {
        let half = dot(&first, y) / 2.0;
        (half, half * along.signum())
    } else {
        let intercept = dot(&across, y) / length / length;
        (dot(&first, y) - along * intercept, intercept)
    };
    (slope / scale_x, intercept / scale_1)
}
