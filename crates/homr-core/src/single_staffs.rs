//! The end of load_and_preprocess_predictions, and detect_single_staffs, of homr/main.py: the staffs of a page with
//! their bar lines and notes, before they are grouped into systems.
use crate::bar_line_detection::{add_bar_lines_to_staffs, detect_bar_lines};
use crate::bounding_boxes::RotatedBoundingBox;
use crate::model::{InputPredictions, Staff};
use crate::noise_filtering::filter_predictions;
use crate::note_detection::{add_notes_to_staffs, combine_noteheads_with_stems, NoteheadWithStem};
use crate::numpy::median;
use crate::staff_detection::{break_wide_fragments, detect_staff, estimate_unit_size_from_clefs, make_lines_stronger};
use crate::symbols::{predict_symbols, PredictedSymbols};
use crate::Error;

/// Prepares what the segmentation gave for all further steps.
pub fn clean_predictions(predictions: InputPredictions) -> Result<InputPredictions, Error> {
    let mut predictions = filter_predictions(predictions)?;
    predictions.staff = make_lines_stronger(&predictions.staff, (1, 2));
    Ok(predictions)
}

/// The staffs, from the top down; fails if there is none. `predictions` come from `clean_predictions`.
pub fn detect_single_staffs(predictions: &InputPredictions) -> Result<Vec<Staff>, Error> {
    let mut symbols = predict_symbols(predictions);
    symbols.staff_fragments = break_wide_fragments(symbols.staff_fragments);
    staffs_from_symbols(predictions, &symbols)
}

/// The rest of `detect_single_staffs`, once the staff fragments are broken up.
pub fn staffs_from_symbols(predictions: &InputPredictions, symbols: &PredictedSymbols) -> Result<Vec<Staff>, Error> {
    let noteheads = combine_noteheads_with_stems(&symbols.noteheads, &symbols.stems_rest);
    let bar_lines = find_bar_lines(&noteheads, symbols)?;
    let mut staffs = detect_staff(
        &predictions.staff,
        &symbols.staff_fragments,
        &symbols.clefs_keys,
        &bar_lines,
        &predictions.symbols,
    )?;
    if staffs.is_empty() {
        return Err(Error::NoStaffs);
    }
    add_bar_lines_to_staffs(&mut staffs, &bar_lines);
    add_notes_to_staffs(&mut staffs, &noteheads, &predictions.notehead)?;
    Ok(staffs)
}

/// The candidates that touch no notehead and no stem, and have the size of a bar line. Fails if the page has neither
/// noteheads nor clefs to tell that size.
pub fn find_bar_lines(
    noteheads: &[NoteheadWithStem],
    symbols: &PredictedSymbols,
) -> Result<Vec<RotatedBoundingBox>, Error> {
    let unit_size = if noteheads.is_empty() {
        estimate_unit_size_from_clefs(&symbols.staff_fragments, &symbols.clefs_keys).ok_or(Error::NoStaffs)?
    } else {
        let heights: Vec<f64> = noteheads.iter().map(|n| n.notehead.size().1).collect();
        median(&heights)
    };
    let mut candidates = symbols.bar_lines.clone();
    candidates.retain(|line| {
        !line.is_overlapping_with_any(noteheads.iter().map(|n| &*n.notehead))
            && !line.is_overlapping_with_any(noteheads.iter().filter_map(|n| n.stem.as_deref()))
    });
    Ok(detect_bar_lines(candidates, unit_size))
}
