//! homr/image_utils.py
use homr_cv::{Image, Point, Rect};

/// Part of an image. Its corners may lie outside, in any order; the last row and column are never part of it.
pub fn crop_image(image: &Image, x1: f64, y1: f64, x2: f64, y2: f64) -> Image {
    crop_image_and_return_new_top(image, x1, y1, x2, y2).0
}

/// The same, with the place of its top left corner in the image. homr gives a view of the image here, but never
/// draws on the image while it still uses the view, or the other way round.
pub fn crop_image_and_return_new_top(image: &Image, x1: f64, y1: f64, x2: f64, y2: f64) -> (Image, Point) {
    let rect = crop_rect((image.width, image.height), x1, y1, x2, y2);
    (image.crop(rect), Point { x: rect.x, y: rect.y })
}

/// What `crop_image` takes from an image of this width and height.
pub fn crop_rect((width, height): (usize, usize), x1: f64, y1: f64, x2: f64, y2: f64) -> Rect {
    let limit = |v: f64, size: usize| v.round_ties_even().min(size as f64 - 1.0).max(0.0) as i32;
    let (left, right) = (limit(x1.min(x2), width), limit(x1.max(x2), width));
    let (top, bottom) = (limit(y1.min(y2), height), limit(y1.max(y2), height));
    Rect { x: left, y: top, width: right - left, height: bottom - top }
}
