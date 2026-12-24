//! threshold with THRESH_OTSU, inverted and for single precision (modules/imgproc/src/thresh.cpp)
//! and the masks made of them.
use crate::{FloatImage, Image};

/// threshold with THRESH_BINARY_INV: 0 where a pixel is above the threshold, `max` elsewhere.
pub fn threshold_binary_inv(image: &Image, threshold: i32, max: u8) -> Image {
    let data = image.data.iter().map(|&v| if v as i32 > threshold { 0 } else { max }).collect();
    Image::new(image.width, image.height, image.channels, data)
}

/// threshold with THRESH_BINARY for single precision.
pub fn threshold_binary_float(image: &FloatImage, threshold: f32, max: f32) -> FloatImage {
    let data = image.data.iter().map(|&v| if v > threshold { max } else { 0.0 }).collect();
    FloatImage::new(image.width, image.height, image.channels, data)
}

/// The threshold THRESH_OTSU finds: the one that separates the dark from the light pixels best.
pub fn otsu_threshold(image: &Image) -> i32 {
    assert_eq!(image.channels, 1);
    let mut counts = [0u32; 256];
    for &v in &image.data {
        counts[v as usize] += 1;
    }
    let scale = 1.0 / image.data.len() as f64;
    let mean = counts.iter().enumerate().map(|(i, &n)| i as f64 * n as f64).sum::<f64>() * scale;
    let (mut mean1, mut share1) = (0.0f64, 0.0f64);
    let (mut best, mut threshold) = (0.0, 0);
    const EPSILON: f64 = f32::EPSILON as f64;
    for (i, &n) in counts.iter().enumerate() {
        let share = n as f64 * scale;
        mean1 *= share1;
        share1 += share;
        let share2 = 1.0 - share1;
        if share1.min(share2) < EPSILON || share1.max(share2) > 1.0 - EPSILON {
            continue;
        }
        mean1 = (mean1 + i as f64 * share) / share1;
        let mean2 = (mean - share1 * mean1) / share2;
        let sigma = share1 * share2 * (mean1 - mean2) * (mean1 - mean2);
        if sigma > best {
            best = sigma;
            threshold = i as i32;
        }
    }
    threshold
}

/// bitwise_and of an image with itself and a mask: 0 where the mask is 0.
pub fn masked(image: &Image, mask: &Image) -> Image {
    assert_eq!((image.width, image.height, 1), (mask.width, mask.height, mask.channels));
    let mut out = image.clone();
    for (p, &m) in out.data.chunks_exact_mut(image.channels).zip(&mask.data) {
        if m == 0 {
            p.fill(0);
        }
    }
    out
}

/// cvtColor with COLOR_GRAY2BGR.
pub fn gray_to_bgr(image: &Image) -> Image {
    assert_eq!(image.channels, 1);
    Image::new(image.width, image.height, 3, image.data.iter().flat_map(|&v| [v; 3]).collect())
}
