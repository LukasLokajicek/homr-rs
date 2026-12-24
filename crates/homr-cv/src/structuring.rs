//! getStructuringElement, and dilate, erode and morphologyEx with a kernel of any shape, the default anchor in the
//! middle and the default border, which never wins (modules/imgproc/src/morph.dispatch.cpp).
use crate::{FloatImage, Image};

/// Which pixels around each one count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kernel {
    pub width: usize,
    pub height: usize,
    /// Row by row.
    pub ones: Vec<bool>,
}

impl Kernel {
    pub fn new(width: usize, height: usize, ones: Vec<bool>) -> Self {
        assert_eq!(ones.len(), width * height, "{width}x{height}");
        assert!(ones.contains(&true), "an empty kernel");
        Kernel { width, height, ones }
    }

    fn from_rows(width: usize, height: usize, row: impl Fn(usize) -> std::ops::Range<usize>) -> Self {
        Kernel::new(
            width,
            height,
            (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).map(|(x, y)| row(y).contains(&x)).collect(),
        )
    }

    /// MORPH_RECT.
    pub fn rect(width: usize, height: usize) -> Self {
        Kernel::from_rows(width, height, |_| 0..width)
    }

    /// MORPH_CROSS.
    pub fn cross(width: usize, height: usize) -> Self {
        Kernel::from_rows(width, height, |y| if y == height / 2 { 0..width } else { width / 2..width / 2 + 1 })
    }

    /// MORPH_ELLIPSE.
    pub fn ellipse(width: usize, height: usize) -> Self {
        if (width, height) == (1, 1) {
            return Kernel::rect(1, 1);
        }
        let (r, c) = ((height / 2) as f64, width / 2);
        let inverse = if r > 0.0 { 1.0 / (r * r) } else { 0.0 };
        Kernel::from_rows(width, height, |y| {
            let dy = y as f64 - r;
            let dx = (c as f64 * ((r * r - dy * dy) * inverse).sqrt()).round_ties_even() as usize;
            c.saturating_sub(dx)..(c + dx + 1).min(width)
        })
    }
}

/// Combines each value with those the kernel covers around it; `start` is the result where it covers none.
fn filter<T: Copy>(
    data: &[T],
    (width, height, channels): (usize, usize, usize),
    kernel: &Kernel,
    start: T,
    op: impl Fn(T, T) -> T + Copy,
) -> Vec<T> {
    let stride = width * channels;
    let mut out = vec![start; data.len()];
    if stride == 0 {
        return out;
    }
    let (anchor_x, anchor_y) = (kernel.width / 2, kernel.height / 2);
    for (y, target) in out.chunks_exact_mut(stride).enumerate() {
        for (i, _) in kernel.ones.iter().enumerate().filter(|(_, &one)| one) {
            let (kx, ky) = (i % kernel.width, i / kernel.width);
            let sy = y + ky;
            if sy < anchor_y || sy - anchor_y >= height {
                continue;
            }
            let source = &data[(sy - anchor_y) * stride..][..stride];
            let shift = kx.abs_diff(anchor_x);
            if shift >= width {
                continue;
            }
            let shift = shift * channels;
            let (to, from) = if kx >= anchor_x {
                (&mut target[..stride - shift], &source[shift..])
            } else {
                (&mut target[shift..], &source[..stride - shift])
            };
            for (t, &v) in to.iter_mut().zip(from) {
                *t = op(*t, v);
            }
        }
    }
    out
}

/// dilate with a kernel of any shape.
pub fn dilate_with(image: &Image, kernel: &Kernel) -> Image {
    let size = (image.width, image.height, image.channels);
    Image::new(size.0, size.1, size.2, filter(&image.data, size, kernel, 0, u8::max))
}

/// erode with a kernel of any shape.
pub fn erode_with(image: &Image, kernel: &Kernel) -> Image {
    let size = (image.width, image.height, image.channels);
    Image::new(size.0, size.1, size.2, filter(&image.data, size, kernel, 255, u8::min))
}

/// morphologyEx with MORPH_CLOSE: `iterations` times dilated, then as many times eroded.
pub fn close_with(image: &Image, kernel: &Kernel, iterations: usize) -> Image {
    let dilated = (0..iterations).fold(image.clone(), |i, _| dilate_with(&i, kernel));
    (0..iterations).fold(dilated, |i, _| erode_with(&i, kernel))
}

/// dilate for single-precision images.
pub fn dilate_float(image: &FloatImage, kernel: &Kernel) -> FloatImage {
    let size = (image.width, image.height, image.channels);
    let larger = |a: f32, b: f32| if b > a { b } else { a };
    FloatImage::new(size.0, size.1, size.2, filter(&image.data, size, kernel, -f32::MAX, larger))
}

/// erode for single-precision images.
pub fn erode_float(image: &FloatImage, kernel: &Kernel) -> FloatImage {
    let size = (image.width, image.height, image.channels);
    let smaller = |a: f32, b: f32| if b < a { b } else { a };
    FloatImage::new(size.0, size.1, size.2, filter(&image.data, size, kernel, f32::MAX, smaller))
}

/// morphologyEx with MORPH_CLOSE for single-precision images.
pub fn close_float(image: &FloatImage, kernel: &Kernel) -> FloatImage {
    erode_float(&dilate_float(image, kernel), kernel)
}
