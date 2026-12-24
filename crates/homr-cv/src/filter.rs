//! filter2D from an 8-bit image to double precision, with the default anchor and border.
use crate::blur::reflect_101;
use crate::Image;

/// The sum of the pixels around each one, weighted by a kernel given row by row (a correlation: it is not turned).
pub fn filter_2d(image: &Image, kernel: &[f64], kw: usize, kh: usize) -> Vec<f64> {
    assert_eq!(image.channels, 1);
    assert_eq!(kernel.len(), kw * kh);
    let (w, h) = (image.width, image.height);
    let (left, up) = (kw / 2, kh / 2);
    let mut out = vec![0f64; w * h];
    if w == 0 {
        return out;
    }
    let mut padded = vec![0f64; w + kw - 1];
    for (y, target) in out.chunks_exact_mut(w).enumerate() {
        for (ky, weights) in kernel.chunks_exact(kw).enumerate() {
            let row = image.row(reflect_101(y as isize + ky as isize - up as isize, h));
            for (p, &v) in padded[left..].iter_mut().zip(row) {
                *p = v as f64;
            }
            for i in (0..left).chain(left + w..w + kw - 1) {
                padded[i] = row[reflect_101(i as isize - left as isize, w)] as f64;
            }
            for (kx, &weight) in weights.iter().enumerate().filter(|(_, &weight)| weight != 0.0) {
                for (t, &v) in target.iter_mut().zip(&padded[kx..]) {
                    *t += v * weight;
                }
            }
        }
    }
    out
}
