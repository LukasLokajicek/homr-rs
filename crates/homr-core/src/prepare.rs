//! The first step of reading a page: homr/autocrop.py, homr/resize.py and homr/color_adjust.py.
use crate::{autocrop, Error};
use homr_cv::{bgr_to_gray, clahe, resample_bicubic, Image, Point};
use std::borrow::Cow;

/// A page ready for the segmentation.
pub struct Prepared {
    /// The page cropped to the paper and resized, in BGR, or in gray if it was given so.
    pub image: Image,
    /// The same in gray, with its contrast evened out.
    pub preprocessed: Image,
    /// Where the crop starts in the page as given.
    pub top_left: Point,
    /// Width and height of the crop before it was resized.
    pub cropped_size: (usize, usize),
}

/// homr reads pages at this width.
pub(crate) const PAGE_WIDTH: usize = 1920;

/// The size of a page as it is read: `PAGE_WIDTH`, with the height in proportion.
pub fn target_size(width: usize, height: usize) -> (usize, usize) {
    if width == PAGE_WIDTH {
        return (width, height);
    }
    // Python's round(): halves go to the even neighbour.
    (PAGE_WIDTH, (height as f64 * (PAGE_WIDTH as f64 / width as f64)).round_ties_even() as usize)
}

pub fn resize_image(image: &Image) -> Image {
    let (width, height) = target_size(image.width, image.height);
    resample_bicubic(image, width, height)
}

pub fn apply_clahe(image: &Image) -> Image {
    let gray = if image.channels == 1 { Cow::Borrowed(image) } else { Cow::Owned(bgr_to_gray(image)) };
    clahe(&gray, 1.0, 8, 8)
}

/// The tallest resized page: far above any real one, and well within the memory of WASM.
const MAX_HEIGHT: usize = 60_000;

/// Prepares a page given in BGR, or a straightened one in gray.
pub fn prepare(page: &Image) -> Result<Prepared, Error> {
    // Autocrop keeps every side beside the paper that has the paper's colour: without colours, all of them.
    let cropped = if page.channels == 1 { None } else { autocrop(page) };
    let (cropped, top_left) = match cropped {
        Some((crop, at)) => (Cow::Owned(crop), at),
        None => (Cow::Borrowed(page), Point::default()),
    };
    if !(1..=MAX_HEIGHT).contains(&target_size(cropped.width, cropped.height).1) {
        return Err(Error::Shape { width: cropped.width, height: cropped.height });
    }
    let image = resize_image(&cropped);
    let preprocessed = apply_clahe(&image);
    Ok(Prepared { image, preprocessed, top_left, cropped_size: (cropped.width, cropped.height) })
}
