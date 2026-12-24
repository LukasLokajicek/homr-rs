use crate::Image;

/// divide for 8-bit images: `scale * a / b` in single precision, rounded; 0 where b is 0.
pub fn divide(a: &Image, b: &Image, scale: f32) -> Image {
    assert!(a.width == b.width && a.height == b.height && a.channels == b.channels);
    // There are only 65536 different answers.
    let answers: Vec<u8> = (0..1usize << 16)
        .map(|i| match (i >> 8, i & 255) {
            (0, _) => 0,
            (b, a) => (a as f32 * scale / b as f32).round_ties_even() as u8,
        })
        .collect();
    let data = a.data.iter().zip(&b.data).map(|(&a, &b)| answers[(b as usize) << 8 | a as usize]).collect();
    Image::new(a.width, a.height, a.channels, data)
}
