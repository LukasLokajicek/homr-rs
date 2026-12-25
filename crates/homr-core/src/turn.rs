//! Finds photos that lie on their side or upside down, as cameras held flat over a page often leave them. Not in homr.
use crate::model::Staff;
use crate::unbend::{find_pieces, FEWEST_PIECES, NARROWEST};
use homr_cv::*;

/// The shorter side of the picture in which the lines are counted.
const SHORTER: usize = 1400;

/// What the network marks of a clef covers at least this many squares of the distance between staff lines.
const CLEF: f64 = 0.8;

/// Turns a picture clockwise by a number of right angles.
pub fn turn(image: &Image, quarters: u8) -> Image {
    let (width, height, channels) = (image.width, image.height, image.channels);
    let quarters = quarters % 4;
    if quarters == 0 {
        return image.clone();
    }
    let size = if quarters == 2 { (width, height) } else { (height, width) };
    let mut data = vec![0; image.data.len()];
    for (y, row) in data.chunks_exact_mut(size.0 * channels).enumerate() {
        for (x, pixel) in row.chunks_exact_mut(channels).enumerate() {
            let (from_x, from_y) = match quarters {
                1 => (y, height - 1 - x),
                2 => (width - 1 - x, height - 1 - y),
                _ => (width - 1 - y, x),
            };
            let at = (from_y * width + from_x) * channels;
            pixel.copy_from_slice(&image.data[at..at + channels]);
        }
    }
    Image::new(size.0, size.1, channels, data)
}

/// Short pieces of staff lines across the picture, and of what would be such on its side.
pub fn count_lines(page: &Image) -> (usize, usize) {
    let shorter = page.width.min(page.height);
    if shorter < NARROWEST || page.width.max(page.height) > shorter * 4 {
        return (0, 0);
    }
    let scaled = |side: usize| (side * SHORTER + shorter / 2) / shorter;
    let gray = resample_bicubic(&bgr_to_gray(page), scaled(page.width), scaled(page.height));
    (find_pieces(&gray).len(), find_pieces(&turn(&gray, 1)).len())
}

/// Whether the staff lines go up and down.
pub fn is_sideways(page: &Image) -> bool {
    let (across, down) = count_lines(page);
    down >= FEWEST_PIECES && down > across
}

/// The percentage of staffs with a clef where they start. `clefs` is the mask of clefs and key signatures.
pub(crate) fn start_with_clefs(staffs: &[Staff], clefs: &Image) -> usize {
    let has_clef = |staff: &&Staff| {
        let unit = staff.average_unit_size;
        let between =
            |from: f64, to: f64, size: usize| (from.max(0.0) as usize).min(size)..(to.max(0.0) as usize).min(size);
        let columns = between(staff.min_x - 2.0 * unit, staff.min_x + 5.0 * unit, clefs.width);
        let rows = between(staff.min_y - 2.0 * unit, staff.max_y + 2.0 * unit, clefs.height);
        let covered: usize = rows.map(|y| clefs.row(y)[columns.clone()].iter().filter(|&&v| v > 0).count()).sum();
        covered as f64 >= CLEF * unit * unit
    };
    staffs.iter().filter(has_clef).count() * 100 / staffs.len().max(1)
}
