//! A part of a resized image is the same as that part of the whole.
use homr_cv::{resize_linear, resize_linear_part, Image, Rect};

#[test]
fn resizes_a_part_like_the_whole() {
    let mut state = 1u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 16
    };
    for channels in [1, 3] {
        let image = Image::new(60, 44, channels, (0..60 * 44 * channels).map(|_| random() as u8).collect());
        // Smaller, half the size (where OpenCV takes the mean), as it is, larger, and larger in one direction only.
        for (width, height) in [(41, 30), (30, 22), (60, 44), (151, 97), (17, 90)] {
            let whole = resize_linear(&image, width, height);
            for _ in 0..50 {
                let (x, y) = (random() as usize % width, random() as usize % height);
                let (w, h) = (random() as usize % (width - x + 1), random() as usize % (height - y + 1));
                let part = Rect { x: x as i32, y: y as i32, width: w as i32, height: h as i32 };
                assert_eq!(resize_linear_part(&image, width, height, part), whole.crop(part), "{part:?}");
            }
        }
    }
}
