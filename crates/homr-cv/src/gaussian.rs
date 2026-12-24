//! GaussianBlur for 8-bit images (modules/imgproc/src/smooth.dispatch.cpp), which OpenCV computes in whole numbers.
use crate::blur::reflect_101;
use crate::Image;

/// The kernel in 256ths, as wide as OpenCV makes it for a sigma. Only its first half and the middle.
fn half_kernel(sigma: f64) -> Vec<u32> {
    let size = (sigma * 6.0 + 1.0).round_ties_even() as usize | 1;
    let radius = size / 2;
    let values: Vec<f64> = (0..radius)
        .map(|i| {
            // In half pixels from the middle.
            let x = 2.0 * (radius - i) as f64;
            (x * x * (-0.125 / (sigma * sigma))).exp()
        })
        .collect();
    let scale = 1.0 / (values.iter().sum::<f64>() * 2.0 + 1.0);
    // The rounding error of each value is carried on to the next, and the middle takes the rest.
    let mut error = 0.0;
    let mut kernel: Vec<u32> = values
        .iter()
        .map(|v| {
            let exact = v * scale * 256.0 + error;
            let rounded = exact.round_ties_even();
            error = exact - rounded;
            rounded as u32
        })
        .collect();
    kernel.push(256 - 2 * kernel.iter().sum::<u32>());
    kernel
}

/// GaussianBlur with a kernel size of (0, 0), for one channel.
pub fn gaussian_blur(image: &Image, sigma: f64) -> Image {
    assert_eq!(image.channels, 1);
    let kernel = half_kernel(sigma);
    let radius = kernel.len() - 1;
    let (w, h) = (image.width, image.height);
    let mut out = Image::filled(w, h, 1, 0);
    if w == 0 || h == 0 {
        return out;
    }
    // Rows blurred sideways, in 256ths, are kept while they are needed.
    let kept = 2 * radius + 1;
    let mut rows = vec![0u16; kept * w];
    let mut padded = vec![0u16; w + 2 * radius];
    let mut blur_row = |y: usize, rows: &mut [u16]| {
        let source = image.row(y);
        for (i, p) in padded.iter_mut().enumerate() {
            *p = if (radius..radius + w).contains(&i) {
                source[i - radius] as u16
            } else {
                source[reflect_101(i as isize - radius as isize, w)] as u16
            };
        }
        let target = &mut rows[y % kept * w..][..w];
        for (t, &p) in target.iter_mut().zip(&padded[radius..]) {
            *t = p * kernel[radius] as u16;
        }
        for (i, &k) in kernel[..radius].iter().enumerate().filter(|(_, &k)| k > 0) {
            for ((t, &a), &b) in target.iter_mut().zip(&padded[i..]).zip(&padded[2 * radius - i..]) {
                *t += (a + b) * k as u16;
            }
        }
    };
    let mut done = 0;
    let mut sums = vec![0u32; w];
    for y in 0..h {
        while done < (y + radius + 1).min(h) {
            blur_row(done, &mut rows);
            done += 1;
        }
        let row = |dy: isize| &rows[reflect_101(y as isize + dy, h) % kept * w..][..w];
        for (s, &v) in sums.iter_mut().zip(row(0)) {
            *s = v as u32 * kernel[radius] + (1 << 15);
        }
        for (i, &k) in kernel[..radius].iter().enumerate().filter(|(_, &k)| k > 0) {
            let k = k as u16;
            let dy = (radius - i) as isize;
            for ((s, &a), &b) in sums.iter_mut().zip(row(-dy)).zip(row(dy)) {
                // Two products of 16 bits are faster than one of 17.
                *s += a as u32 * k as u32 + b as u32 * k as u32;
            }
        }
        for (o, &s) in out.row_mut(y).iter_mut().zip(&sums) {
            *o = (s >> 16) as u8;
        }
    }
    out
}
