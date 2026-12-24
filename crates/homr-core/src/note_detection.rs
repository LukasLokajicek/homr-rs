//! homr/note_detection.py
use crate::bounding_boxes::{touch_candidates, BoundingEllipse, RotatedBoundingBox};
use crate::constants::NOTEHEAD_SIZE_RATIO;
use crate::model::{Note, Staff, StemDirection, SymbolOnStaff};
use crate::staff_detection::compare;
use crate::Error;
use homr_cv::{Image, RotatedRect};
use std::ops::Range;

#[derive(Clone, Debug)]
pub struct NoteheadWithStem {
    pub notehead: BoundingEllipse,
    pub stem: Option<RotatedBoundingBox>,
    pub stem_direction: Option<StemDirection>,
}

/// Left, top, right and bottom, in whole pixels.
type Bounds = [i32; 4];

/// The indices `start:stop` takes in Python, where negative numbers count from the end.
fn slice(start: i32, stop: i32, length: usize) -> Range<usize> {
    let index = |v: i32| if v < 0 { length.saturating_sub(v.unsigned_abs() as usize) } else { length.min(v as usize) };
    index(start)..index(stop).max(index(start))
}

/// Moves top and bottom to the first and last row with something in it, with a pixel of margin. Bounds without
/// anything stay as they are.
fn adjust_bounds([left, top, right, bottom]: Bounds, noteheads: &Image) -> Bounds {
    let columns = slice(left, right, noteheads.width);
    let rows = slice(top, bottom, noteheads.height);
    let has_ink = |&y: &usize| noteheads.row(y)[columns.clone()].iter().any(|&v| v > 0);
    let (Some(first), Some(last)) = (rows.clone().find(has_ink), rows.clone().rfind(has_ink)) else {
        return [left, top, right, bottom];
    };
    let row = |y: usize| (y - rows.start) as i32 + top;
    [left, row(first) - 1, right, row(last) + 1]
}

fn center_of([left, top, right, bottom]: Bounds) -> (i32, i32) {
    let middle = |a: i32, b: i32| ((a + b) as f64 / 2.0).round_ties_even() as i32;
    (middle(left, right), middle(top, bottom))
}

/// Splits bounds that are too wide or too high for one notehead. Gives none for bounds that are too flat.
fn split_bounds(bounds: Bounds, noteheads: &Image, unit_size: f64) -> Vec<Bounds> {
    let [left, top, right, bottom] = bounds;
    let (width, height) = ((right - left) as f64, bottom - top);
    let note_width = NOTEHEAD_SIZE_RATIO * unit_size;
    if (width - note_width).abs() > (width - note_width * 2.0).abs() {
        let center = center_of(bounds).0;
        let mut parts = Vec::new();
        for half in [[left, top, center, bottom], [center, top, right, bottom]] {
            parts.extend(split_bounds(adjust_bounds(half, noteheads), noteheads, unit_size));
        }
        if !parts.is_empty() {
            return parts.into_iter().flat_map(|part| split_bounds(part, noteheads, unit_size)).collect();
        }
    }
    let count = (height as f64 / unit_size).round_ties_even() as i32;
    let part = if count > 0 { height / count } else { 0 };
    (0..count).map(|i| [left, top + i * part, right, top + (i + 1) * part]).collect()
}

/// The segmentation can join noteheads that touch.
fn split_clumps_of_noteheads(
    notehead: &NoteheadWithStem,
    noteheads: &Image,
    unit_size: f64,
) -> Result<Vec<NoteheadWithStem>, Error> {
    // Below this a notehead is so small that Python would halve a box one pixel wide forever.
    if unit_size < 0.52 {
        return Err(Error::Unreadable("The lines of a staff are too close to each other".into()));
    }
    let whole = &notehead.notehead;
    let ((left, top), (right, bottom)) = (whole.top_left(), whole.bottom_right());
    let parts = split_bounds([left as i32, top as i32, right as i32, bottom as i32], noteheads, unit_size);
    if parts.len() <= 1 {
        return Ok(vec![notehead.clone()]);
    }
    let part = |bounds: Bounds| {
        let (x, y) = center_of(bounds);
        let [left, top, right, bottom] = bounds;
        let size = ((right - left) as f64, (bottom - top) as f64);
        let rect = RotatedRect { center: (x as f64, y as f64), size, angle: 0.0 };
        let ellipse = BoundingEllipse::new(rect, whole.contours.clone(), whole.debug_id);
        NoteheadWithStem { notehead: ellipse, ..notehead.clone() }
    };
    Ok(parts.into_iter().map(part).collect())
}

/// Finds the stem of each notehead, which also tells which vertical lines are stems and which can be bar lines. The
/// result is ordered from the top of the page down.
pub fn combine_noteheads_with_stems(
    noteheads: &[BoundingEllipse],
    stems: &[RotatedBoundingBox],
) -> Vec<NoteheadWithStem> {
    let mut noteheads = noteheads.to_vec();
    noteheads.sort_by(|a, b| compare(a.center().1, b.center().1));
    let with_stem = |notehead: BoundingEllipse| {
        let thickened = notehead.make_box_thicker(15);
        let stem = touch_candidates(stems, &thickened, 0).map(|i| &stems[i]).find(|s| s.is_overlapping(&thickened));
        let direction = |stem: &RotatedBoundingBox| {
            if stem.center().1 < notehead.center().1 {
                StemDirection::Up
            } else {
                StemDirection::Down
            }
        };
        NoteheadWithStem { stem_direction: stem.map(direction), stem: stem.cloned(), notehead }
    };
    noteheads.into_iter().map(with_stem).collect()
}

/// Adds to each staff the notes on it and on its ledger lines. A note between two staffs can be added to both.
/// `notehead_mask` is the segmentation's.
pub fn add_notes_to_staffs(
    staffs: &mut [Staff],
    noteheads: &[NoteheadWithStem],
    notehead_mask: &Image,
) -> Result<(), Error> {
    for staff in staffs {
        let mut notes = Vec::new();
        for chunk in noteheads {
            if !staff.is_on_staff_zone(&chunk.notehead) {
                continue;
            }
            let Some(point) = staff.get_at(chunk.notehead.center().0) else { continue };
            let unit_size = point.average_unit_size;
            let (width, height) = chunk.notehead.size();
            if width < 0.5 * unit_size || height < 0.5 * unit_size {
                continue;
            }
            for part in split_clumps_of_noteheads(chunk, notehead_mask, staff.average_unit_size)? {
                let (width, height) = part.notehead.size();
                if width < 0.5 * unit_size
                    || width > 3.0 * unit_size
                    || height < 0.5 * unit_size
                    || height > 2.0 * unit_size
                {
                    continue;
                }
                let position = point.find_position_in_unit_sizes(&part.notehead);
                notes.push(SymbolOnStaff::Note(Note::new(part.notehead, position, part.stem, part.stem_direction)));
            }
        }
        staff.symbols.extend(notes);
    }
    Ok(())
}
