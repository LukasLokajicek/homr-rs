//! Pictures of a page after the steps of its reading, for those who wait for it. Not in homr. Nothing of the
//! reading depends on them.
use crate::layout::Bounds;
use crate::model::{InputPredictions, MultiStaff};
use crate::staff_parsing::staffs_in_reading_order;
use crate::straighten::Corners;
use crate::{Image, Stage};
use homr_cv::{on_its_own, resize_area};

/// The longer side of a picture, in pixels: enough to look at closely on a screen.
const LONGEST: usize = 1200;

/// What a step made of the page.
#[derive(Clone, Debug)]
pub struct StepPicture {
    /// The step that is done. A step that changed nothing has no picture.
    pub stage: Stage,
    /// The page after it, in gray or BGR; none if it is the one of the step before.
    pub image: Option<Image>,
    /// For `Straighten`: the corners of the paper as shares of the page as given, from the top left clockwise. None if
    /// the page was flattened by its staff lines. For `Prepare`: those of what was cropped, if anything was cut off.
    pub corners: Option<Corners>,
    /// For `Staffs`: where the staffs are, as shares of the picture, in the order they are read in.
    pub staffs: Vec<Bounds>,
}

/// The size of the small picture. Pages are never enlarged.
fn small_size(width: usize, height: usize) -> (usize, usize) {
    let longest = width.max(height).max(1);
    if longest <= LONGEST {
        return (width, height);
    }
    let small = |side: usize| ((side * LONGEST + longest / 2) / longest).max(1);
    (small(width), small(height))
}

fn shrink(image: &Image) -> Image {
    let (width, height) = small_size(image.width, image.height);
    on_its_own(|| resize_area(image, width, height))
}

/// Corners in pixels as shares of the page.
fn shares(corners: Corners, page: &Image) -> Corners {
    corners.map(|[x, y]| [x / page.width as f64, y / page.height as f64].map(|share| share.clamp(0.0, 1.0)))
}

pub(crate) fn straightened(image: &Image, corners: Option<Corners>, page: &Image) -> StepPicture {
    let corners = corners.map(|corners| shares(corners, page));
    StepPicture { stage: Stage::Straighten, image: Some(shrink(image)), corners, staffs: Vec::new() }
}

/// What the networks read. `cropped` are the corners of the crop on the page as given.
pub(crate) fn prepared(image: &Image, cropped: Option<Corners>, page: &Image) -> StepPicture {
    let corners = cropped.map(|corners| shares(corners, page));
    StepPicture { stage: Stage::Prepare, image: Some(shrink(image)), corners, staffs: Vec::new() }
}

/// The page with a colour for each kind of symbol.
pub(crate) fn segmented(found: &InputPredictions) -> StepPicture {
    // In BGR. The staff lines come first, as the symbols lie on them.
    let kinds = [
        (&found.staff, [190.0, 170.0, 150.0]),
        (&found.symbols, [60.0, 150.0, 40.0]),
        (&found.stems_rest, [200.0, 90.0, 30.0]),
        (&found.clefs_keys, [190.0, 50.0, 150.0]),
        (&found.notehead, [40.0, 40.0, 220.0]),
    ];
    let (width, height) = small_size(found.staff.width, found.staff.height);
    let mut data = vec![255.0; width * height * 3];
    for (mask, colour) in kinds {
        let covered = on_its_own(|| resize_area(&mask_to_full(mask), width, height));
        for (pixel, &share) in data.chunks_exact_mut(3).zip(&covered.data) {
            // Thin lines would hardly be seen at this size.
            let share = (share as f32 / 255.0 * 2.0).min(1.0);
            pixel.iter_mut().zip(colour).for_each(|(p, c)| *p += (c - *p) * share);
        }
    }
    let image = Image::new(width, height, 3, data.into_iter().map(|v: f32| v.round() as u8).collect());
    StepPicture { stage: Stage::Segmentation, image: Some(image), corners: None, staffs: Vec::new() }
}

/// 0 and 1 as black and white.
fn mask_to_full(mask: &Image) -> Image {
    Image::new(mask.width, mask.height, 1, mask.data.iter().map(|&v| v * 255).collect())
}

/// The staffs on the page of `Prepare`, which is `width` times `height`.
pub(crate) fn staffs(systems: &[MultiStaff], width: usize, height: usize) -> StepPicture {
    let (width, height) = (width as f64, height as f64);
    let share = |v: f64, size: f64| (v / size).clamp(0.0, 1.0);
    let staffs = staffs_in_reading_order(systems).into_iter().map(|staff| Bounds {
        top: share(staff.min_y, height),
        bottom: share(staff.max_y, height),
        left: share(staff.min_x, width),
        right: share(staff.max_x, width),
    });
    StepPicture { stage: Stage::Staffs, image: None, corners: None, staffs: staffs.collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_are_small_and_never_enlarged() {
        assert_eq!(small_size(1920, 2716), (848, 1200));
        assert_eq!(small_size(4000, 3000), (1200, 900));
        assert_eq!(small_size(300, 200), (300, 200));
        assert_eq!(small_size(100_000, 3), (1200, 1));
    }

    #[test]
    fn symbols_get_their_colours() {
        let blank = || Image::filled(2400, 2400, 1, 0);
        let mut notehead = blank();
        (0..1200).for_each(|y| notehead.row_mut(y)[..1200].fill(1));
        let found = InputPredictions {
            original: blank(),
            preprocessed: blank(),
            notehead,
            symbols: blank(),
            staff: blank(),
            clefs_keys: blank(),
            stems_rest: blank(),
        };
        let image = segmented(&found).image.unwrap();
        assert_eq!((image.width, image.height, image.channels), (1200, 1200, 3));
        assert_eq!((&image.row(10)[..3], &image.row(900)[..3]), (&[40, 40, 220][..], &[255; 3][..]));
    }
}
