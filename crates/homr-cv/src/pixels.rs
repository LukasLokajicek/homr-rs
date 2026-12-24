use crate::{on_its_own, Image};

/// cvtColor with COLOR_BGR2GRAY: fixed-point weights with 15 bits.
pub fn bgr_to_gray(image: &Image) -> Image {
    assert_eq!(image.channels, 3);
    let mut out = vec![0u8; image.width * image.height];
    for (y, row) in out.chunks_exact_mut(image.width.max(1)).enumerate() {
        on_its_own(|| {
            for (o, p) in row.iter_mut().zip(image.row(y).chunks_exact(3)) {
                *o = ((p[0] as u32 * 3735 + p[1] as u32 * 19235 + p[2] as u32 * 9798 + (1 << 14)) >> 15) as u8;
            }
        });
    }
    Image::new(image.width, image.height, 1, out)
}

/// threshold with THRESH_BINARY: `max` where a pixel is above the threshold, which may lie outside 0..=255.
pub fn threshold_binary(image: &Image, threshold: i32, max: u8) -> Image {
    let mut out = image.clone();
    for row in out.data.chunks_mut(image.stride().max(1)) {
        on_its_own(|| row.iter_mut().for_each(|v| *v = if *v as i32 > threshold { max } else { 0 }));
    }
    out
}
