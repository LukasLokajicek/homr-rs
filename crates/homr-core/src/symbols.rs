//! PredictedSymbols and predict_symbols of homr/main.py: boxes around what the segmentation found.
use crate::bar_line_detection::prepare_bar_line_image;
use crate::bounding_boxes::{
    create_bounding_ellipses, create_rotated_bounding_boxes, BoundingEllipse, BoxOptions, RotatedBoundingBox,
};
use crate::model::InputPredictions;

#[derive(Clone, Debug)]
pub struct PredictedSymbols {
    pub noteheads: Vec<BoundingEllipse>,
    /// Pieces of staff lines.
    pub staff_fragments: Vec<RotatedBoundingBox>,
    pub clefs_keys: Vec<RotatedBoundingBox>,
    pub stems_rest: Vec<RotatedBoundingBox>,
    /// Candidates: stems and rests are among them.
    pub bar_lines: Vec<RotatedBoundingBox>,
}

pub fn predict_symbols(predictions: &InputPredictions) -> PredictedSymbols {
    let any = BoxOptions::default();
    let fragments = BoxOptions { merge: false, min_size: (5.0, 1.0), max_size: (10000.0, 100.0) };
    let clefs_keys = BoxOptions { min_size: (20.0, 40.0), max_size: (1000.0, 1000.0), ..any };
    let bar_lines = BoxOptions { merge: false, min_size: (1.0, 5.0), ..any };
    PredictedSymbols {
        noteheads: create_bounding_ellipses(&predictions.notehead, BoxOptions { min_size: (4.0, 4.0), ..any }),
        staff_fragments: create_rotated_bounding_boxes(&predictions.staff, fragments),
        clefs_keys: create_rotated_bounding_boxes(&predictions.clefs_keys, clefs_keys),
        stems_rest: create_rotated_bounding_boxes(&predictions.stems_rest, any),
        bar_lines: create_rotated_bounding_boxes(&prepare_bar_line_image(&predictions.stems_rest), bar_lines),
    }
}
