//! homr/noise_filtering.py: blanks parts of the page whose staff mask is noisy, such as the texture of a desk.
use crate::constants::IMAGE_NOISE_LIMIT;
use crate::model::InputPredictions;
use crate::{Error, Image, Rect};
use homr_cv::{filter_2d, masked};

/// How much neighboring pixels differ. Not inlined, for the reason that `on_its_own` gives.
#[inline(never)]
fn estimate_noise(gray: &Image) -> f64 {
    const KERNEL: [f64; 9] = [1.0, -2.0, 1.0, -2.0, 4.0, -2.0, 1.0, -2.0, 1.0];
    // Whole numbers, so the order of adding them does not matter.
    let sum: f64 = filter_2d(gray, &KERNEL, 3, 3).iter().map(|v| v.abs()).sum();
    sum / (gray.width * gray.height) as f64
}

/// 255 where the page is to be kept, or None to keep all of it.
fn create_noise_mask(gray: &Image) -> Result<Option<Image>, Error> {
    let (cell_width, cell_height) = (gray.width / 20, gray.height / 20);
    if cell_width == 0 || cell_height == 0 {
        return Err(Error::Shape { width: gray.width, height: gray.height });
    }
    let cells: Vec<Rect> = (0..gray.height)
        .step_by(cell_height)
        .flat_map(|y| (0..gray.width).step_by(cell_width).map(move |x| (x, y)))
        .map(|(x, y)| Rect {
            x: x as i32,
            y: y as i32,
            width: cell_width.min(gray.width - x) as i32,
            height: cell_height.min(gray.height - y) as i32,
        })
        .collect();
    let columns = gray.width.div_ceil(cell_width);
    // homr stores the noise in 8 bits, where NumPy keeps the lowest ones: noise of 256 counts as none.
    let is_noisy: Vec<bool> =
        cells.iter().map(|&cell| estimate_noise(&gray.crop(cell)) as i32 as u8 as i32 > IMAGE_NOISE_LIMIT).collect();
    let has_noisy_neighbor = |i: usize| {
        let column = i % columns;
        i >= columns && is_noisy[i - columns]
            || column > 0 && is_noisy[i - 1]
            || i + columns < cells.len() && is_noisy[i + columns]
            || column + 1 < columns && is_noisy[i + 1]
    };
    let mut mask = Image::filled(gray.width, gray.height, 1, 255);
    let mut filtered = 0;
    for (i, cell) in cells.iter().enumerate() {
        if is_noisy[i] && has_noisy_neighbor(i) {
            filtered += 1;
            for y in cell.y..cell.y + cell.height {
                mask.row_mut(y as usize)[cell.x as usize..][..cell.width as usize].fill(0);
            }
        }
    }
    // With more than half of the page noisy, the filter itself must be wrong.
    Ok((filtered > 0 && filtered * 2 <= cells.len()).then_some(mask))
}

pub fn filter_predictions(prediction: InputPredictions) -> Result<InputPredictions, Error> {
    let mut staff = prediction.staff.clone();
    staff.data.iter_mut().for_each(|v| *v = v.wrapping_mul(255));
    let Some(mask) = create_noise_mask(&staff)? else { return Ok(prediction) };
    Ok(InputPredictions {
        original: masked(&prediction.original, &mask),
        preprocessed: masked(&prediction.preprocessed, &mask),
        notehead: masked(&prediction.notehead, &mask),
        symbols: masked(&prediction.symbols, &mask),
        staff: masked(&prediction.staff, &mask),
        clefs_keys: masked(&prediction.clefs_keys, &mask),
        stems_rest: masked(&prediction.stems_rest, &mask),
    })
}
