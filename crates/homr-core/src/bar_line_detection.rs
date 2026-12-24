//! homr/bar_line_detection.py
use crate::bounding_boxes::RotatedBoundingBox;
use crate::constants::{bar_line_max_width, bar_line_min_height};
use crate::model::{BarLine, Staff, SymbolOnStaff};
use homr_cv::{box_points, dilate, Image};

/// Closes small gaps in bar lines.
pub fn prepare_bar_line_image(image: &Image) -> Image {
    dilate(image, 3, 5)
}

/// Keeps the candidates that have the size of a bar line.
pub fn detect_bar_lines(mut candidates: Vec<RotatedBoundingBox>, unit_size: f64) -> Vec<RotatedBoundingBox> {
    candidates.retain(|b| b.size().1 >= bar_line_min_height(unit_size) && b.size().0 <= bar_line_max_width(unit_size));
    candidates
}

/// Adds the bar lines which reach from the top to the bottom line of a staff. One through a whole system is added to
/// each of its staffs.
pub fn add_bar_lines_to_staffs(staffs: &mut [Staff], bar_lines: &[RotatedBoundingBox]) {
    for bar_line in bar_lines {
        let corners = box_points(&bar_line.rect);
        // In single precision, as NumPy's mean.
        let x = (corners.iter().fold(0.0, |sum, c| sum + c.0) / 4.0) as f64;
        let top = corners.iter().map(|c| c.1).fold(f32::INFINITY, f32::min) as f64;
        let bottom = corners.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max) as f64;
        for staff in staffs.iter_mut() {
            let Some(point) = staff.get_at(x) else { continue };
            let (first, last) = (point.y[0], point.y[point.y.len() - 1]);
            let unit_size = (last - first) / (point.y.len() - 1) as f64;
            if top <= first + 0.5 * unit_size && bottom >= last - 0.5 * unit_size {
                let center = (x, (first + last) / 2.0);
                staff.symbols.push(SymbolOnStaff::BarLine(BarLine { center, bounds: bar_line.clone() }));
            }
        }
    }
}
