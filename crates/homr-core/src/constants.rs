//! homr/constants.py
pub const NUMBER_OF_LINES_ON_A_STAFF: usize = 5;
pub const MAX_NUMBER_OF_LEDGER_LINES: usize = 4;
pub const STAFF_LINE_SEGMENT_X_TOLERANCE: f64 = 10.0;
pub const DURATION_OF_QUARTER: i32 = 16;
pub const IMAGE_NOISE_LIMIT: i32 = 50;
pub const STAFF_POSITION_TOLERANCE: f64 = 50.0;
/// In degrees.
pub const MAX_ANGLE_FOR_LINES_TO_BE_PARALLEL: f64 = 10.0;
/// Width by height.
pub const NOTEHEAD_SIZE_RATIO: f64 = 1.285714;

pub fn tolerance_for_staff_line_detection(unit_size: f64) -> f64 {
    unit_size / 3.0
}

pub fn max_line_gap_size(unit_size: f64) -> f64 {
    5.0 * unit_size
}

pub fn is_short_line(unit_size: f64) -> f64 {
    unit_size / 5.0
}

pub fn is_short_connected_line(unit_size: f64) -> f64 {
    2.0 * unit_size
}

pub fn bar_line_max_width(unit_size: f64) -> f64 {
    2.0 * unit_size
}

pub fn bar_line_min_height(unit_size: f64) -> f64 {
    3.0 * unit_size
}

pub fn black_spot_removal_threshold(unit_size: f64) -> f64 {
    2.0 * unit_size
}
